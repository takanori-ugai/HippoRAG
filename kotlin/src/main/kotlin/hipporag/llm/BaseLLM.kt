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

    /** Requests structured output for an extraction whose result contains [arrayField]. */
    fun inferStructured(
        messages: List<Message>,
        arrayField: String,
    ): LlmResult = infer(messages)
}
