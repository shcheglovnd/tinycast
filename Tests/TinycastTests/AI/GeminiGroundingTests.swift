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

        #expect(
            native.absoluteString
                == "https://generativelanguage.googleapis.com/v1beta/models/\(Self.model):streamGenerateContent?alt=sse"
        )
        #expect(configuration.shape(for: normal) == .openAICompatible)
        #expect(configuration.shape(for: scoped) == .openAICompatible)
        #expect(configuration.endpointURL.path.hasSuffix("/openai/chat/completions"))

        let body = AIRequestBody.make(grounded, configuration: configuration)
        let tools = try #require(body["tools"] as? [[String: Any]])
        #expect(tools.count == 1)
        #expect(tools.first?["google_search"] as? [String: String] == [:])
        let system = try #require(body["systemInstruction"] as? [String: [[String: String]]])
        #expect(system["parts"] == [["text": "Answer clearly."]])
        let contents = try #require(body["contents"] as? [[String: Any]])
        #expect(contents.compactMap { $0["role"] as? String } == ["user", "model", "user"])
        let parts = try #require(contents.last?["parts"] as? [[String: Any]])
        #expect(parts.last?["inlineData"] as? [String: String] == ["mimeType": "image/png", "data": "AQ=="])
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

    @Test func heliumOffersGooglesLevelsEvenWithOlderDeclarations() {
        let model = "gemini-helium"
        let connection = AIConnection(
            provider: .gemini, models: [model],
            reasoningOptions: [model: .init(efforts: ["default", "low", "none"], defaultEffort: "default")])
        let options = connection.reasoningOptions(for: model)
        #expect(options?.efforts == ["auto", "minimal", "low", "medium", "high", "xhigh"])
        #expect(options?.resolvedEffort(nil) == "auto")
        #expect(connection.offeredEffort("none", for: model) == nil)
        #expect(connection.offeredEffort("xhigh", for: model) == "xhigh")
        #expect(!connection.takesDeclaredLevels(for: model))

        var gateway = connection
        gateway.baseURL = "https://gateway.example/v1"
        gateway.declareLevels(["low"], for: model)
        #expect(gateway.takesDeclaredLevels(for: model))
        #expect(gateway.reasoningOptions(for: model)?.efforts == ["default", "low", "none"])
    }

    @Test(arguments: ["auto", "minimal", "low", "medium", "high", "xhigh"])
    func heliumSendsOnlyTheChosenLevelOnBothGoogleRoutes(_ effort: String) throws {
        let configuration = AIHTTPConfiguration(
            provider: .gemini, baseURL: Self.google, model: "gemini-helium", effort: effort)
        let messages = [AIMessage(role: .user, text: "Hello")]
        let plain = AIRequestBody.make(AIRequest(messages: messages), configuration: configuration)
        let grounded = AIRequestBody.make(
            AIRequest(messages: messages, webSearch: true), configuration: configuration)
        let generation = try #require(grounded["generationConfig"] as? [String: Any])
        let thinking = generation["thinkingConfig"] as? [String: String]
        if effort == "auto" {
            #expect(plain["reasoning_effort"] == nil)
            #expect(generation["thinkingConfig"] == nil)
        } else {
            #expect(plain["reasoning_effort"] as? String == effort)
            #expect(thinking == ["thinkingLevel": effort.uppercased()])
        }
    }

    @MainActor
    @Test func savedHeliumSelectionsShowAutoUntilAValidLevelIsChosen() throws {
        let scratch = try ScratchDefaults()
        let settings = AISettingsStore(defaults: scratch.defaults)
        let connection = AIConnection(provider: .gemini, models: ["gemini-helium"])
        settings.save(connection)
        let selection = AIModelSelection.api(connection: connection.id, model: "gemini-helium", effort: nil)
        #expect(settings.resolvingHeliumEffort(in: selection)?.effort == "auto")
        #expect(settings.resolvingHeliumEffort(in: selection.withEffort("default"))?.effort == "auto")
        #expect(settings.resolvingHeliumEffort(in: selection.withEffort("none"))?.effort == "auto")
        #expect(settings.resolvingHeliumEffort(in: selection.withEffort("high"))?.effort == "high")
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
                .geminiGrounding(GeminiGrounding(sources: [Self.source], suggestionsHTML: Self.widget)),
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

    @MainActor
    @Test func onlyTheLocalHistoryKeepsTheAnswerTextAndExpiresIt() throws {
        let scratch = try ScratchDirectory("gemini-grounding")
        let date = Date(timeIntervalSince1970: 2_000_000_000)
        let store = ChatHistoryStore(directory: scratch.url, now: { date })
        let grounding = GeminiGrounding(sources: [Self.source], suggestionsHTML: Self.widget)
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
        #expect(saved.requestMessages().map(\.text) == ["What's new?"])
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
