package hipporag.utils

import hipporag.llm.BaseLLM
import hipporag.prompts.PromptTemplateManager
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException

private val logger = KotlinLogging.logger {}

/** Groups paragraphs by title in order of first occurrence. */
fun mergeElementsWithSameFirstLine(
    elements: List<String>,
    prefix: String = "Wikipedia Title: ",
): List<String> {
    val merged = linkedMapOf<String, StringBuilder>()
    for (element in elements) {
        val title = element.substringBefore('\n')
        val previous = merged[title]
        if (previous == null) {
            merged[title] = StringBuilder(prefix).append(element)
        } else {
            previous.append('\n').append(element.substring(title.length).trim('\n'))
        }
    }
    return merged.values.map { it.toString() }
}

/** Generates one IRCoT thought using retrieved passages and the previous thoughts. */
fun reasonStep(
    dataset: String,
    promptTemplateManager: PromptTemplateManager,
    query: String,
    passages: List<String>,
    thoughts: List<String>,
    llmModel: BaseLLM,
): String {
    val templateDataset = if (dataset == "hotpotqa_train") "hotpotqa" else dataset
    val context = if (templateDataset == "hotpotqa") mergeElementsWithSameFirstLine(passages) else passages
    val prompt =
        buildString {
            for (passage in context) append(passage).append("\n\n")
            append("Question: ").append(query).append("\nThought:")
            append(thoughts.joinToString(" "))
        }
    val messages = promptTemplateManager.render("ircot_$templateDataset", promptUser = prompt)
    return try {
        llmModel.infer(messages).response
    } catch (e: CancellationException) {
        throw e
    } catch (e: InterruptedException) {
        throw e
    } catch (e: Exception) {
        logger.warn(e) { "IRCoT reasoning request failed." }
        ""
    }
}
