package hipporag.llm

import hipporag.utils.LlmResult
import hipporag.utils.Message

/**
 * Abstraction for chat-oriented language models.
 */
interface BaseLLM {
    /**
     * Performs inference for the given [messages].
     */
    fun infer(messages: List<Message>): LlmResult

    /** Performs inference with a per-request output token limit. */
    fun infer(
        messages: List<Message>,
        maxOutputTokens: Int,
    ): LlmResult = infer(messages)

    /** Requests structured output for an extraction whose result contains [arrayField]. */
    fun inferStructured(
        messages: List<Message>,
        arrayField: String,
    ): LlmResult = infer(messages)
}
