import Foundation

/// A chat as it travels to another Mac. Attachments and grounded results stay where added.
struct ChatSyncPayload: Codable, Sendable {
    struct Message: Codable, Sendable {
        let id: UUID
        let role: ChatMessage.Role
        let text: String
        let state: ChatMessage.State
        let sentAt: Date
        let searches: [ChatSearch]
        let toolUses: [ChatToolUse]
        let reasoning: [ChatReasoning]
        let usage: AIUsage?
        let toolScope: String?
        let isGeminiGrounded: Bool?
    }

    let id: UUID
    let createdAt: Date
    let updatedAt: Date
    let messages: [Message]
    let model: AIModelSelection?
    let preset: ChatPreset.Stamp?
    let customTitle: String?
    let generatedTitle: String?
    let isPinned: Bool

    init(session: ChatSession, conversation: ChatConversation) {
        id = session.id
        createdAt = session.createdAt
        updatedAt = session.updatedAt
        messages = session.messages.map { message in
            Message(
                id: message.id, role: message.role, text: message.isGeminiGrounded ? "" : message.text,
                state: message.state,
                sentAt: message.sentAt, searches: message.searches, toolUses: message.toolUses,
                reasoning: message.reasoning, usage: message.usage, toolScope: message.toolScope,
                isGeminiGrounded: message.isGeminiGrounded ? true : nil)
        }
        model = session.model
        preset = session.preset
        customTitle = conversation.customTitle
        generatedTitle = conversation.generatedTitle
        isPinned = conversation.isPinned
    }

    /// Rebuilt over this Mac's copy, so an image or document added here is kept with its message.
    func session(keepingAttachmentsOf local: ChatSession?) -> ChatSession {
        let localMessages = Dictionary(
            (local?.messages ?? []).map { ($0.id, $0) },
            uniquingKeysWith: { first, _ in first })
        return ChatSession(
            id: id, createdAt: createdAt, updatedAt: updatedAt,
            messages: messages.map { message in
                let original = localMessages[message.id]
                let grounded = message.isGeminiGrounded == true || original?.isGeminiGrounded == true
                return ChatMessage(
                    id: message.id, role: message.role, text: grounded ? original?.text ?? "" : message.text,
                    state: message.state,
                    sentAt: message.sentAt, images: original?.images ?? [],
                    documents: original?.documents ?? [], searches: message.searches,
                    toolUses: message.toolUses, reasoning: message.reasoning, usage: message.usage,
                    toolScope: message.toolScope, isGeminiGrounded: grounded)
            },
            model: model, preset: preset)
    }
}
