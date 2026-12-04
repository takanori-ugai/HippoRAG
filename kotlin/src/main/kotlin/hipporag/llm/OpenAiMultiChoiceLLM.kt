package hipporag.llm

import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.openai.internal.OpenAiClient
import dev.langchain4j.model.openai.internal.chat.ChatCompletionRequest
import dev.langchain4j.model.openai.internal.chat.ResponseFormatType
import hipporag.config.BaseConfig
import hipporag.utils.LlmResult
import hipporag.utils.Message
import java.time.Duration

/** Sends multi-choice requests and returns the first choice, as the Python LLM interface does. */
internal class OpenAiMultiChoiceLLM(
    config: BaseConfig,
    apiKey: String,
    private val structuredFormat: ResponseFormat?,
) : BaseLLM {
    private val client =
        OpenAiClient
            .builder()
            .baseUrl(config.llmBaseUrl ?: "https://api.openai.com/v1")
            .apiKey(apiKey)
            .connectTimeout(Duration.ofSeconds(60))
            .readTimeout(Duration.ofSeconds(60))
            .build()
    private val model = config.llmName
    private val temperature = config.temperature
    private val seed = config.seed
    private val maxTokens = config.maxNewTokens
    private val choices = config.numGenChoices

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
        val request =
            ChatCompletionRequest
                .builder()
                .model(model)
                .temperature(temperature)
                .seed(seed)
                .n(choices)
        val limit = maxOutputTokens ?: maxTokens
        if (usesGptCompletionLimit(model)) request.maxCompletionTokens(limit) else request.maxTokens(limit)
        when (format) {
            ResponseFormat.JSON -> request.responseFormat(ResponseFormatType.JSON_OBJECT)
            ResponseFormat.TEXT -> request.responseFormat(ResponseFormatType.TEXT)
        }
        for (message in messages) {
            when (message.role.lowercase()) {
                "system" -> request.addSystemMessage(message.content)
                "assistant", "ai" -> request.addAssistantMessage(message.content)
                "user" -> request.addUserMessage(message.content)
                else -> throw IllegalArgumentException("Unsupported message role: '${message.role}'")
            }
        }

        val response = client.chatCompletion(request.build()).execute()
        val first = response.choices().firstOrNull() ?: error("Chat completion returned no choices")
        val usage = response.usage()
        return chatResult(
            first.message()?.content(),
            first.finishReason(),
            usage?.promptTokens(),
            usage?.completionTokens(),
            usage?.totalTokens(),
        )
    }
}
