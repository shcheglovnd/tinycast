import Foundation
import Testing

@testable import Tinycast

struct GeminiGroundingTests {
    private static let google = URL(string: AIProviderKind.gemini.defaultBaseURL)!
    private static let model = "gemini-3-flash-preview"
    private static let widget = "<div>Search suggestions</div>"
    private static let source = ChatReference(title: "Swift", url: URL(string: "https://swift.org/blog/")!)

    @Test func googleSearchMakesANativeRequestOnlyWhenEnabledAndUnscoped() throws {
        let configuration = AIHTTPConfiguration(provider: .gemini, baseURL: Self.google, model: Self.model)
        let messages = [
            AIMessage(role: .user, text: "Earlier question"),
            AIMessage(role: .assistant, text: "Earlier reply"),
            AIMessage(
                role: .user, text: "Use this image", images: [AIImage(data: Data([1]), mimeType: "image/png")]
            )
        ]
        let grounded = AIRequest(instructions: "Answer clearly.", messages: messages, webSearch: true)
        let tool = AITool(name: "find", description: "Find", parameters: .object([:]), origin: "test")
        let normal = AIRequest(messages: messages)
        let scoped = grounded.continuing(with: messages, tools: [tool])
        let native = configuration.endpointURL(for: configuration.shape(for: grounded))

        #expect(native.absoluteString == "https://generativelanguage.googleapis.com/v1/interactions")
        #expect(configuration.shape(for: normal) == .openAICompatible)
        #expect(configuration.shape(for: scoped) == .openAICompatible)
        #expect(configuration.endpointURL.path.hasSuffix("/openai/chat/completions"))

        let body = AIRequestBody.make(grounded, configuration: configuration)
        let tools = try #require(body["tools"] as? [[String: Any]])
        #expect(tools as? [[String: String]] == [["type": "google_search"]])
        #expect(body["stream"] as? Bool == true)
        #expect(body["store"] as? Bool == false)
        #expect(body["system_instruction"] as? String == "Answer clearly.")
        let steps = try #require(body["input"] as? [[String: Any]])
        #expect(steps.compactMap { $0["type"] as? String } == ["user_input", "model_output", "user_input"])
        let parts = try #require(steps.last?["content"] as? [[String: String]])
        #expect(parts.last == ["type": "image", "mime_type": "image/png", "data": "AQ=="])
    }

    @Test(arguments: [
        "https://proxy.example/v1beta/openai",
        "http://generativelanguage.googleapis.com/v1beta/openai",
        "https://generativelanguage.googleapis.com:8443/v1beta/openai",
        "https://user@generativelanguage.googleapis.com/v1beta/openai"
    ])
    func gatewaysDoNotOfferNativeSearch(_ base: String) throws {
        let url = try #require(URL(string: base))
        #expect(!AIProviderKind.gemini.offersWebSearch(at: url))
        #expect(AIProviderKind.gemini.offersWebSearch(at: Self.google))
        let configuration = AIHTTPConfiguration(provider: .gemini, baseURL: url, model: Self.model)
        #expect(configuration.shape(for: AIRequest(messages: [], webSearch: true)) == .openAICompatible)
    }

    @Test(arguments: ["default", "auto", "minimal", "low", "medium", "high", "xhigh"])
    func declaredGeminiEffortUsesTheSelectedRequestFormat(_ effort: String) throws {
        let configuration = AIHTTPConfiguration(
            provider: .gemini, baseURL: Self.google, model: "test-gemini-model", effort: effort)
        let messages = [AIMessage(role: .user, text: "Hello")]
        let plain = AIRequestBody.make(AIRequest(messages: messages), configuration: configuration)
        let grounded = AIRequestBody.make(
            AIRequest(messages: messages, webSearch: true), configuration: configuration)
        let generation = try #require(grounded["generation_config"] as? [String: Any])
        if effort == "auto" || effort == "default" {
            #expect(plain["reasoning_effort"] == nil)
            #expect(generation["thinking_level"] == nil)
        } else {
            #expect(plain["reasoning_effort"] as? String == effort)
            #expect(generation["thinking_level"] as? String == effort)
        }
    }

    @Test func geminiThinkingBudgetsUseGenerateContent() throws {
        let configuration = AIHTTPConfiguration(
            provider: .gemini, baseURL: Self.google, model: "gemini-2.5-flash", effort: "low")
        let request = AIRequest(messages: [AIMessage(role: .user, text: "Hello")], webSearch: true)
        let shape = configuration.shape(for: request)
        #expect(shape == .geminiGrounded)
        #expect(
            configuration.endpointURL(for: shape).absoluteString
                == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse")
        let body = AIRequestBody.make(request, configuration: configuration)
        let generation = try #require(body["generationConfig"] as? [String: Any])
        #expect(generation["thinkingConfig"] as? [String: Int] == ["thinkingBudget": 1_024])
    }

    @Test func interactionsStreamTextAfterSuggestionsAndCollectCitationsBeforeCompletion() throws {
        var decoder = AIStreamDecoder(shape: .geminiInteractions)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"interaction.created","interaction":{"object":"interaction","model":"gemini-test"}}
            """)).isEmpty)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.start","step":{"type":"google_search_call"}}
            """)) == [.searching(nil)])
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"google_search_result","result":[{}]}}
            """)).isEmpty)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"google_search_result","result":[{"search_suggestions":"\(Self.widget)"}]}}
            """)) == [
                .searched(nil), .geminiGrounding(GeminiGrounding(sources: [], suggestions: [Self.widget]))
            ])
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"text","text":"Swift news"}}
            """)) == [.text("Swift news")])
        #expect(!decoder.isTerminal)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"text","text":" today."}}
            """)) == [.text(" today.")])
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"text_annotation_delta","annotations":[
            {"type":"url_citation","title":"Swift","url":"https://swift.org/blog/"},
            {"type":"url_citation","title":"Duplicate","url":"https://swift.org/blog/"},
            {"type":"url_citation","title":"Ignore","url":"file:///private/ignore"}]}}
            """)) == [
                .geminiGrounding(GeminiGrounding(sources: [Self.source], suggestions: [Self.widget]))
            ])
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"interaction.completed","interaction":{"status":"completed","usage":{
            "total_input_tokens":11,"total_output_tokens":18,"total_thought_tokens":4}}}
            """)) == [
                .usage(AIUsage(inputTokens: 11, outputTokens: 22, reasoningTokens: 4)), .finished
            ])
        #expect(decoder.isTerminal)
    }

    @Test func interactionsStreamOrdinaryAnswersWithSearchAvailable() throws {
        var decoder = AIStreamDecoder(shape: .geminiInteractions)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.start","step":{"type":"model_output"}}
            """)).isEmpty)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"text","text":"DETR uses object queries"}}
            """)) == [.text("DETR uses object queries")])
        #expect(!decoder.isTerminal)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"text","text":" to locate objects."}}
            """)) == [.text(" to locate objects.")])
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"interaction.completed","interaction":{"status":"completed"}}
            """)) == [.finished])
        #expect(decoder.isTerminal)
    }

    @Test func interactionsReleaseNoGroundedTextWithoutTheSuggestions() throws {
        var decoder = AIStreamDecoder(shape: .geminiInteractions)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"google_search_call"}}
            """)) == [.searching(nil)])
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.start","step":{"type":"model_output"}}
            """)).isEmpty)
        #expect(try decoder.feed(Self.frame("""
            {"event_type":"step.delta","delta":{"type":"text","text":"Still waiting"}}
            """)).isEmpty)
        #expect(throws: AIProviderError.malformedResponse) {
            try decoder.feed(Self.frame("""
                {"event_type":"interaction.completed","interaction":{"status":"completed"}}
                """))
        }
    }

    @Test func theStreamKeepsTheAnswerWithItsSourcesAndWidget() throws {
        var decoder = AIStreamDecoder(shape: .geminiGrounded)
        #expect(
            try decoder.feed(
                Self.frame(
                    """
                    {"candidates":[{"content":{"parts":[{"text":"private thought","thought":true},{"text":"Swift news"}]}}]}
                    """)
            ).isEmpty)
        #expect(
            try decoder.feed(
                Self.frame(
                    """
                    {"candidates":[{"groundingMetadata":{"groundingChunks":[
                    {"web":{"uri":"https://swift.org/blog/","title":"Swift"}},
                    {"web":{"uri":"file:///private/test","title":"Ignore"}}
                    ]}}]}
                    """)
            ).isEmpty)

        let end = Self.frame(
            """
            {"candidates":[{"content":{"parts":[{"text":" today."}]},"finishReason":"STOP",
            "groundingMetadata":{"searchEntryPoint":{"renderedContent":"\(Self.widget)"},
            "groundingChunks":[{"web":{"uri":"https://swift.org/blog/","title":"Swift"}}]}}]}
            """)
        #expect(try decoder.feed(end.prefix(17)).isEmpty)
        #expect(
            try decoder.feed(end.dropFirst(17)) == [
                .searching(nil), .searched(nil),
                .geminiGrounding(GeminiGrounding(sources: [Self.source], suggestions: [Self.widget])),
                .text("Swift news today.")
            ])
        #expect(
            try decoder.feed(
                Self.frame(
                    """
                    {"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":18}}
                    """)) == [.usage(AIUsage(inputTokens: 11, outputTokens: 18))])
        #expect(try decoder.finish() == [.finished])
        #expect(decoder.isTerminal)
    }

    @Test func anUngroundedAnswerNeedsANormalEndBeforeItsTextIsReleased() throws {
        let body = Self.frame(#"{"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}"#)
        var interrupted = AIStreamDecoder(shape: .geminiGrounded)
        #expect(try interrupted.feed(body).isEmpty)
        #expect(try interrupted.finish().isEmpty)
        #expect(!interrupted.isTerminal)

        var normal = AIStreamDecoder(shape: .geminiGrounded)
        #expect(try normal.feed(body).isEmpty)
        #expect(try normal.feed(Self.frame(#"{"candidates":[{"finishReason":"STOP"}]}"#)).isEmpty)
        #expect(try normal.finish() == [.text("Hello"), .finished])
    }

    @Test func anIncompleteGroundedAnswerDoesNotAppearWithoutTheWidget() throws {
        var decoder = AIStreamDecoder(shape: .geminiGrounded)
        #expect(
            try decoder.feed(
                Self.frame(
                    """
                    {"candidates":[{"content":{"parts":[{"text":"Result"}]},"finishReason":"STOP",
                    "groundingMetadata":{"webSearchQueries":["news"]}}]}
                    """)
            ).isEmpty)
        #expect(throws: AIProviderError.malformedResponse) { try decoder.finish() }
    }

    @Test func providerErrorsRemoveTheKey() {
        var decoder = AIStreamDecoder(shape: .geminiGrounded, secrets: ["sample-key"])
        #expect(throws: AIProviderError.responseFailed("Invalid credential [redacted].")) {
            try decoder.feed(Self.frame(#"{"error":{"message":"Invalid credential sample-key."}}"#))
        }
    }

    @Test func followUpsKeepTheEarlierSearchTurnAnswered() throws {
        let first = ChatMessage(role: .user, text: "What is the title of RFC 9110?")
        let result = ChatMessage(role: .assistant, text: "HTTP Semantics", isGeminiGrounded: true)
        let followUp = ChatMessage(role: .user, text: "What about RFC 9111?")
        let session = ChatSession(messages: [first, result, followUp])
        let request = AIRequest(messages: session.requestMessages(), webSearch: true)

        #expect(request.messages.map(\.role) == [.user, .assistant, .user])
        #expect(request.messages.first?.text == first.text)
        #expect(request.messages.last?.text == followUp.text)
        #expect(session.sentMessageCount() == request.messages.count)
        #expect(session.requestMessages(textBudget: followUp.text.utf8.count).map(\.text) == [followUp.text])

        let configuration = AIHTTPConfiguration(provider: .gemini, baseURL: Self.google, model: Self.model)
        let body = AIRequestBody.make(request, configuration: configuration)
        let steps = try #require(body["input"] as? [[String: Any]])
        #expect(steps.compactMap { $0["type"] as? String } == ["user_input", "model_output", "user_input"])
        let encoded = try JSONSerialization.data(withJSONObject: body)
        #expect(!String(decoding: encoded, as: UTF8.self).contains(result.text))
    }

    @MainActor
    @Test func onlyTheLocalHistoryKeepsTheAnswerTextAndExpiresIt() throws {
        let scratch = try ScratchDirectory("gemini-grounding")
        let date = Date(timeIntervalSince1970: 2_000_000_000)
        let store = ChatHistoryStore(directory: scratch.url, now: { date })
        let grounding = GeminiGrounding(sources: [Self.source], suggestions: [Self.widget])
        let answer = ChatMessage(
            role: .assistant, text: "Grounded news", sentAt: date, geminiGrounding: grounding)
        let session = ChatSession(
            createdAt: date, messages: [ChatMessage(role: .user, text: "What's new?", sentAt: date), answer])
        store.save(session)

        let saved = try #require(store.session(id: session.id))
        let savedReply = try #require(saved.messages.last)
        #expect(savedReply.text == answer.text)
        #expect(savedReply.isGeminiGrounded)
        #expect(savedReply.geminiGrounding == nil)
        #expect(saved.requestMessages().map(\.role) == [.user, .assistant])
        #expect(!saved.requestMessages().contains { $0.text == answer.text })
        #expect(ChatTitle.description(of: saved) == "User: What's new?")
        #expect(saved.preview == "What's new?")
        #expect(!saved.markdownTranscript(title: "News").contains(answer.text))

        let payload = ChatSyncPayload(session: session, conversation: session.summary)
        let syncContents = try JSONEncoder().encode(payload)
        let json = String(decoding: syncContents, as: UTF8.self)
        #expect(!json.contains(answer.text))
        #expect(!json.contains(Self.source.url.absoluteString))
        #expect(!json.contains(Self.widget))
        #expect(payload.session(keepingAttachmentsOf: saved).messages.last?.text == answer.text)
        #expect(payload.session(keepingAttachmentsOf: nil).messages.last?.text == "")
        store.close()

        let future = ChatHistoryStore(directory: scratch.url, now: { date + 731 * 86_400 })
        future.load()
        let expired = try #require(future.session(id: session.id))
        #expect(expired.messages.last?.text == "")
        #expect(expired.messages.last?.isGeminiGrounded == true)
        #expect(expired.messages.first?.text == "What's new?")
    }

    private static func frame(_ body: String) -> Data {
        Data(("data: " + body.replacingOccurrences(of: "\n", with: " ") + "\n\n").utf8)
    }
}
