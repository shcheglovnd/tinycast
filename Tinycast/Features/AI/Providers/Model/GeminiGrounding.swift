import Foundation

struct GeminiGrounding: Equatable, Sendable {
    let sources: [ChatReference]
    let suggestions: [String]

    static func reference(title: String?, url: URL) -> ChatReference? {
        guard url.scheme == "https", url.host() != nil, url.user() == nil, url.password() == nil else {
            return nil
        }
        return ChatReference(title: title ?? ChatReference.host(of: url), url: url)
    }
}

enum GeminiGroundedRequest {
    private static let host = "generativelanguage.googleapis.com"

    static func supports(_ url: URL?) -> Bool {
        guard let url, url.scheme == "https", url.host()?.lowercased() == host,
            url.port == nil || url.port == 443, url.user() == nil, url.password() == nil,
            url.query() == nil, url.fragment() == nil
        else { return false }
        return url.path().trimmingCharacters(in: CharacterSet(charactersIn: "/")) == "v1beta/openai"
    }

    static func endpoint(model: String) -> URL {
        URL(string: "https://\(host)/v1beta/models")!
            .appending(component: model + ":streamGenerateContent")
            .appending(queryItems: [URLQueryItem(name: "alt", value: "sse")])
    }

    static func body(_ request: AIRequest, configuration: AIHTTPConfiguration) -> [String: Any] {
        let systemParts =
            ([request.instructions] + request.messages.filter { $0.role == .system }.map(\.text))
            .compactMap { text in text.flatMap { $0.isEmpty ? nil : $0 } }
        var generation: [String: Any] = [
            "maxOutputTokens": configuration.maxOutputTokens ?? request.maxOutputTokens
        ]
        if let thinking = thinkingConfig(configuration) { generation["thinkingConfig"] = thinking }
        var body: [String: Any] = [
            "contents": request.messages.compactMap(content),
            "tools": [["google_search": [String: String]()]],
            "generationConfig": generation
        ]
        if !systemParts.isEmpty {
            body["systemInstruction"] = ["parts": systemParts.map { ["text": $0] }]
        }
        return body
    }

    private static func content(_ message: AIMessage) -> [String: Any]? {
        guard message.role == .user || message.role == .assistant else { return nil }
        var parts: [[String: Any]] = []
        if !message.text.isEmpty { parts.append(["text": message.text]) }
        parts += message.images.map { inlineData($0.data, mimeType: $0.mimeType) }
        parts += message.documents.map { inlineData($0.data, mimeType: $0.mimeType) }
        guard !parts.isEmpty else { return nil }
        return ["role": message.role == .assistant ? "model" : "user", "parts": parts]
    }

    private static func inlineData(_ data: Data, mimeType: String) -> [String: Any] {
        ["inlineData": ["mimeType": mimeType, "data": data.base64EncodedString()]]
    }

    private static func thinkingConfig(_ configuration: AIHTTPConfiguration) -> [String: Any]? {
        guard let effort = configuration.requestedEffort else { return nil }
        if configuration.model.hasPrefix("gemini-2.5-") {
            let budgets = ["none": 0, "minimal": 1_024, "low": 1_024, "medium": 8_192, "high": 24_576]
            return budgets[effort].map { ["thinkingBudget": $0] }
        }
        guard ["minimal", "low", "medium", "high", "xhigh"].contains(effort) else { return nil }
        return ["thinkingLevel": effort.uppercased()]
    }
}

struct GeminiGroundedStreamDecoder: Sendable {
    private var sources: [ChatReference] = []
    private var suggestionsHTML: String?
    private var hasGroundingMetadata = false
    private var hasFinishReason = false
    private var pendingText = ""
    private(set) var isTerminal = false

    mutating func decode(_ payload: String, secrets: [String]) throws -> [AIStreamEvent] {
        let data = Data(payload.utf8)
        guard let chunk = try? JSONDecoder().decode(Chunk.self, from: data) else {
            throw AIProviderError.malformedResponse
        }
        if let error = chunk.error?.message {
            throw AIProviderError.responseFailed(AIProviderFailure.kept(error, secrets: secrets))
        }
        let candidate = chunk.candidates?.first
        let text = candidate?.content?.parts?.compactMap { $0.thought == true ? nil : $0.text }.joined() ?? ""
        let metadata = candidate?.groundingMetadata
        if let reason = candidate?.finishReason, reason != "FINISH_REASON_UNSPECIFIED" {
            hasFinishReason = true
        }
        var events: [AIStreamEvent] = []
        if let metadata { events += groundingEvents(for: metadata) }
        pendingText += text
        if suggestionsHTML != nil, !pendingText.isEmpty {
            events.append(.text(pendingText))
            pendingText = ""
        }
        if let usage = chunk.usageMetadata { events.append(.usage(usage.value)) }
        return events
    }

    mutating func finish() throws -> [AIStreamEvent] {
        guard hasFinishReason, !isTerminal else { return [] }
        if hasGroundingMetadata, suggestionsHTML == nil { throw AIProviderError.malformedResponse }
        isTerminal = true
        let events: [AIStreamEvent] = pendingText.isEmpty ? [] : [.text(pendingText)]
        pendingText = ""
        return events + [.finished]
    }

    private mutating func groundingEvents(for metadata: Metadata) -> [AIStreamEvent] {
        var seen = Set(sources.map(\.url))
        let added = metadata.sources.filter { seen.insert($0.url).inserted }
        sources += added
        let previousHTML = suggestionsHTML
        if let html = metadata.searchEntryPoint?.renderedContent, !html.isEmpty { suggestionsHTML = html }
        hasGroundingMetadata = hasGroundingMetadata || metadata.includesSearch
        guard let suggestionsHTML, previousHTML != suggestionsHTML || !added.isEmpty else { return [] }
        let search: [AIStreamEvent] = previousHTML == nil ? [.searching(nil), .searched(nil)] : []
        return search + [
            .geminiGrounding(GeminiGrounding(sources: sources, suggestions: [suggestionsHTML]))
        ]
    }

    private struct Chunk: Decodable {
        struct ErrorBody: Decodable { let message: String? }
        struct Candidate: Decodable {
            struct Content: Decodable {
                struct Part: Decodable {
                    let text: String?
                    let thought: Bool?
                }
                let parts: [Part]?
            }
            let content: Content?
            let finishReason: String?
            let groundingMetadata: Metadata?
        }

        struct UsageMetadata: Decodable {
            let promptTokenCount: Int?
            let candidatesTokenCount: Int?
            let cachedContentTokenCount: Int?
            let thoughtsTokenCount: Int?

            var value: AIUsage {
                AIUsage(
                    inputTokens: promptTokenCount, outputTokens: candidatesTokenCount,
                    cachedInputTokens: cachedContentTokenCount, reasoningTokens: thoughtsTokenCount)
            }
        }

        let error: ErrorBody?
        let candidates: [Candidate]?
        let usageMetadata: UsageMetadata?
    }

    private struct Metadata: Decodable {
        struct EntryPoint: Decodable { let renderedContent: String? }
        struct Chunk: Decodable {
            struct Web: Decodable {
                let uri: URL?
                let title: String?
            }
            let web: Web?
        }
        let searchEntryPoint: EntryPoint?
        let groundingChunks: [Chunk]?

        let webSearchQueries: [String]?

        var includesSearch: Bool {
            !(webSearchQueries ?? []).isEmpty || !(groundingChunks ?? []).isEmpty
        }

        var sources: [ChatReference] {
            (groundingChunks ?? []).compactMap { chunk in
                guard let web = chunk.web, let url = web.uri else { return nil }
                return GeminiGrounding.reference(title: web.title, url: url)
            }
        }
    }
}
