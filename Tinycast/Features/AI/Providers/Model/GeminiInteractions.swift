import Foundation

enum GeminiInteractionsRequest {
    static let endpoint = URL(string: "https://generativelanguage.googleapis.com/v1/interactions")!

    static func body(_ request: AIRequest, configuration: AIHTTPConfiguration) -> [String: Any] {
        let instructions =
            ([request.instructions] + request.messages.filter { $0.role == .system }.map(\.text))
            .compactMap { $0 }.filter { !$0.isEmpty }
        var generation: [String: Any] = [
            "max_output_tokens": configuration.maxOutputTokens ?? request.maxOutputTokens
        ]
        if let effort = configuration.requestedEffort, ["minimal", "low", "medium", "high", "xhigh"].contains(effort) {
            generation["thinking_level"] = effort
        }
        var body: [String: Any] = [
            "model": configuration.model,
            "input": request.messages.compactMap(step),
            "tools": [["type": "google_search"]],
            "stream": true,
            "store": false,
            "generation_config": generation
        ]
        if !instructions.isEmpty { body["system_instruction"] = instructions.joined(separator: "\n\n") }
        return body
    }

    private static func step(_ message: AIMessage) -> [String: Any]? {
        guard message.role == .user || message.role == .assistant else { return nil }
        var content: [[String: String]] = []
        if !message.text.isEmpty { content.append(["type": "text", "text": message.text]) }
        content += message.images.map {
            ["type": "image", "mime_type": $0.mimeType, "data": $0.data.base64EncodedString()]
        }
        content += message.documents.map {
            ["type": "document", "mime_type": $0.mimeType, "data": $0.data.base64EncodedString()]
        }
        guard !content.isEmpty else { return nil }
        return ["type": message.role == .user ? "user_input" : "model_output", "content": content]
    }
}

struct GeminiInteractionsStreamDecoder: Sendable {
    private var sources: [ChatReference] = []
    private var suggestions: [String] = []
    private var hasSearch = false
    private var hasModelOutput = false
    private var pendingText = ""
    private(set) var isTerminal = false

    mutating func decode(_ payload: String, secrets: [String]) throws -> [AIStreamEvent] {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let event = try? decoder.decode(Event.self, from: Data(payload.utf8)) else {
            throw AIProviderError.malformedResponse
        }
        if event.error != nil || event.eventType == "error" || event.eventType == "interaction.failed" {
            throw AIProviderError.responseFailed(
                AIProviderFailure.described(AIProviderFailure.stopped, said: event.error?.message, secrets: secrets))
        }
        switch event.eventType {
        case "step.start" where event.step?.type == "google_search_call" || event.step?.type == "google_search_result":
            return beginSearch()
        case "step.start" where event.step?.type == "model_output":
            hasModelOutput = true
            return canShowText ? releasePendingText() : []
        case "step.delta":
            return event.delta.map { receive($0) } ?? []
        case "interaction.completed":
            return try finish(event.interaction)
        default:
            return []
        }
    }

    private mutating func receive(_ delta: Event.Delta) -> [AIStreamEvent] {
        switch delta.type {
        case "text":
            guard let text = delta.text, !text.isEmpty else { return [] }
            if canShowText { return [.text(text)] }
            pendingText += text
            return []
        case "google_search_call":
            return beginSearch()
        case "google_search_result":
            hasSearch = true
            let needsSearchEnd = suggestions.isEmpty
            let oldCount = suggestions.count
            for html in (delta.result ?? []).compactMap(\.searchSuggestions)
            where !html.isEmpty && !suggestions.contains(html) {
                suggestions.append(html)
            }
            guard suggestions.count > oldCount else { return [] }
            let status: [AIStreamEvent] = needsSearchEnd ? [.searched(nil)] : []
            return status + [groundingEvent] + releasePendingText()
        case "text_annotation_delta":
            let references = (delta.annotations ?? []).compactMap(\.reference)
            var seen = Set(sources.map(\.url))
            let added = references.filter { seen.insert($0.url).inserted }
            guard !added.isEmpty else { return [] }
            hasSearch = true
            sources += added
            return suggestions.isEmpty ? [] : [groundingEvent]
        default:
            return []
        }
    }

    private mutating func beginSearch() -> [AIStreamEvent] {
        guard !hasSearch else { return [] }
        hasSearch = true
        return [.searching(nil)]
    }

    /// Gemini reports search steps before the final output they ground.
    private var canShowText: Bool { !suggestions.isEmpty || (hasModelOutput && !hasSearch) }

    private mutating func finish(_ interaction: Event.Interaction?) throws -> [AIStreamEvent] {
        guard let interaction, interaction.status == "completed" || interaction.status == "incomplete" else {
            throw AIProviderError.responseFailed(AIProviderFailure.stopped)
        }
        if hasSearch, suggestions.isEmpty { throw AIProviderError.malformedResponse }
        isTerminal = true
        let events = releasePendingText()
        let usage = interaction.usage.map { [AIStreamEvent.usage($0.value)] } ?? []
        return events + usage + [.finished]
    }

    private var groundingEvent: AIStreamEvent {
        .geminiGrounding(GeminiGrounding(sources: sources, suggestions: suggestions))
    }

    private mutating func releasePendingText() -> [AIStreamEvent] {
        guard !pendingText.isEmpty else { return [] }
        let text = pendingText
        pendingText = ""
        return [.text(text)]
    }

    private struct Event: Decodable {
        struct ErrorBody: Decodable { let message: String? }
        struct Step: Decodable { let type: String }
        struct Delta: Decodable {
            struct Result: Decodable { let searchSuggestions: String? }
            struct Annotation: Decodable {
                let type: String
                let url: String?
                let title: String?

                var reference: ChatReference? {
                    guard type == "url_citation", let url, let parsed = URL(string: url) else { return nil }
                    return GeminiGrounding.reference(title: title, url: parsed)
                }
            }

            let type: String
            let text: String?
            let result: [Result]?
            let annotations: [Annotation]?
        }

        struct Interaction: Decodable {
            struct Usage: Decodable {
                let totalInputTokens: Int?
                let totalOutputTokens: Int?
                let totalCachedTokens: Int?
                let totalThoughtTokens: Int?

                var value: AIUsage {
                    AIUsage(
                        inputTokens: totalInputTokens,
                        outputTokens: totalOutputTokens.map { $0 + (totalThoughtTokens ?? 0) },
                        cachedInputTokens: totalCachedTokens, reasoningTokens: totalThoughtTokens)
                }
            }
            let status: String?
            let usage: Usage?
        }

        let eventType: String
        let error: ErrorBody?
        let step: Step?
        let delta: Delta?
        let interaction: Interaction?
    }
}
