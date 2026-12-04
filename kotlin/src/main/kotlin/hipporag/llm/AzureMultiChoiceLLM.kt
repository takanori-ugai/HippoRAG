package hipporag.llm

import com.azure.ai.openai.OpenAIClientBuilder
import com.azure.ai.openai.models.ChatCompletionsJsonResponseFormat
import com.azure.ai.openai.models.ChatCompletionsOptions
import com.azure.ai.openai.models.ChatCompletionsTextResponseFormat
import com.azure.ai.openai.models.ChatRequestAssistantMessage
import com.azure.ai.openai.models.ChatRequestSystemMessage
import com.azure.ai.openai.models.ChatRequestUserMessage
import com.azure.core.credential.KeyCredential
import com.azure.core.http.policy.FixedDelayOptions
import com.azure.core.http.policy.RetryOptions
import dev.langchain4j.model.chat.request.ResponseFormat
import hipporag.config.BaseConfig
import hipporag.utils.LlmResult
import hipporag.utils.Message
import java.time.Duration

/** Uses Azure's completion API for requests that return more than one choice. */
internal class AzureMultiChoiceLLM(
    config: BaseConfig,
    endpoint: String,
    private val deployment: String,
    apiKey: String,
    private val structuredFormat: ResponseFormat?,
) : BaseLLM {
    private val client =
        OpenAIClientBuilder()
            .endpoint(endpoint)
            .credential(KeyCredential(apiKey))
            .retryOptions(RetryOptions(FixedDelayOptions(0, Duration.ofSeconds(1))))
            .buildClient()
    private val temperature = config.temperature
    private val seed = config.seed?.toLong()
    private val maxTokens = config.maxNewTokens
    private val gptCompletionLimit = usesGptCompletionLimit(config.llmName)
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
        val chatMessages =
            messages.map {
                when (it.role.lowercase()) {
                    "system" -> ChatRequestSystemMessage(it.content)
                    "assistant", "ai" -> ChatRequestAssistantMessage(it.content)
                    "user" -> ChatRequestUserMessage(it.content)
                    else -> throw IllegalArgumentException("Unsupported message role: '${it.role}'")
                }
            }
        val request =
            ChatCompletionsOptions(chatMessages)
                .setTemperature(temperature)
                .setSeed(seed)
                .setN(choices)
        val limit = maxOutputTokens ?: maxTokens
        if (gptCompletionLimit) request.setMaxCompletionTokens(limit) else request.setMaxTokens(limit)
        when (format) {
            ResponseFormat.JSON -> request.setResponseFormat(ChatCompletionsJsonResponseFormat())
            ResponseFormat.TEXT -> request.setResponseFormat(ChatCompletionsTextResponseFormat())
        }

        val response = client.getChatCompletions(deployment, request)
        val first = response.choices.firstOrNull() ?: error("Chat completion returned no choices")
        val usage = response.usage
        return chatResult(
            first.message?.content,
            first.finishReason?.toString(),
            usage?.promptTokens,
            usage?.completionTokens,
            usage?.totalTokens,
        )
    }
}
