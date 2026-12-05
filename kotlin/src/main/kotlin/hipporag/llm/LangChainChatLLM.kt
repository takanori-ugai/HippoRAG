package hipporag.llm

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.openai.OpenAiChatRequestParameters
import hipporag.utils.LlmResult
import hipporag.utils.Message

/**
 * Adapter for LangChain4j chat models to the [BaseLLM] interface.
 */
class LangChainChatLLM(
    private val model: ChatModel,
    private val structuredFormat: ResponseFormat? = null,
    private val gptCompletionLimit: Boolean = false,
) : BaseLLM {
    /**
     * Sends [messages] to the underlying LangChain4j model.
     */
    override fun infer(messages: List<Message>): LlmResult = infer(messages, format = null)

    override fun infer(
        messages: List<Message>,
        maxOutputTokens: Int,
    ): LlmResult = infer(messages, format = null, maxOutputTokens = maxOutputTokens)

    override fun inferStructured(
        messages: List<Message>,
        arrayField: String,
    ): LlmResult = infer(messages, structuredFormat)

    private fun infer(
        messages: List<Message>,
        format: ResponseFormat?,
        maxOutputTokens: Int? = null,
    ): LlmResult {
        val request = ChatRequest.builder().messages(messages.map { toChatMessage(it) })
        if (gptCompletionLimit && maxOutputTokens != null) {
            val parameters =
                OpenAiChatRequestParameters
                    .builder()
                    .maxCompletionTokens(maxOutputTokens)
                    .responseFormat(format)
                    .build()
            request.parameters(parameters)
        } else {
            if (format != null) request.responseFormat(format)
            if (maxOutputTokens != null) request.maxOutputTokens(maxOutputTokens)
        }
        val response = model.chat(request.build())
        val tokenUsage = response.tokenUsage()
        return chatResult(
            response.aiMessage().text(),
            response.finishReason()?.name?.lowercase(),
            tokenUsage?.inputTokenCount(),
            tokenUsage?.outputTokenCount(),
            tokenUsage?.totalTokenCount(),
        )
    }

    private fun toChatMessage(message: Message): ChatMessage =
        when (message.role.lowercase()) {
            "system" -> SystemMessage.from(message.content)
            "assistant", "ai" -> AiMessage.from(message.content)
            "user" -> UserMessage.from(message.content)
            else -> throw IllegalArgumentException("Unsupported message role: '${message.role}'")
        }
}

internal fun chatResult(
    text: String?,
    finishReason: String?,
    promptTokens: Int?,
    completionTokens: Int?,
    totalTokens: Int?,
): LlmResult =
    LlmResult(
        response = text.orEmpty(),
        metadata =
            buildMap {
                finishReason?.let { put("finish_reason", it) }
                promptTokens?.let { put("prompt_tokens", it) }
                completionTokens?.let { put("completion_tokens", it) }
                totalTokens?.let { put("total_tokens", it) }
            },
    )
