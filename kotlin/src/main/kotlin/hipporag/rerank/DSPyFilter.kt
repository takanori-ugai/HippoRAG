package hipporag.rerank

import hipporag.llm.BaseLLM
import hipporag.prompts.BEST_DSPY_PROMPT_JSON
import hipporag.utils.Message
import hipporag.utils.jsonWithDefaults
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import java.io.File

/**
 * DSPy-inspired reranker that filters candidate facts using an LLM prompt.
 */
class DSPyFilter(
    private val llmModel: BaseLLM,
    private val rerankDspyFilePath: String? = null,
) {
    private val logger = KotlinLogging.logger {}
    private val json = jsonWithDefaults { ignoreUnknownKeys = true }

    private val oneInputTemplate =
        """
        [[ ## question ## ]]
        {question}

        [[ ## fact_before_filter ## ]]
        {fact_before_filter}

        Respond with the corresponding output fields, starting with the field `[[ ## fact_after_filter ## ]]` (must be formatted as a valid Python Fact), and then ending with the marker for `[[ ## completed ## ]]`.
        """.trimIndent()

    private val oneOutputTemplate =
        """
        [[ ## fact_after_filter ## ]]
        {fact_after_filter}

        [[ ## completed ## ]]
        """.trimIndent()

    private val messageTemplate: List<Message> = buildTemplate()

    /**
     * Reranks [candidateFacts] for [query], returning filtered indices and facts.
     *
     * @param query The search query to match against.
     * @param candidateFacts List of candidate fact triples to filter.
     * @param candidateFactIndices Original indices of the candidate facts.
     * @param lenAfterRerank Maximum number of results to return after reranking.
     * @return Triple of (filtered indices, filtered facts, metadata map with model response or error).
     *         Returns no facts if LLM inference fails.
     */
    fun rerank(
        query: String,
        candidateFacts: List<List<String>>,
        candidateFactIndices: List<Int>,
        lenAfterRerank: Int,
    ): Triple<List<Int>, List<List<String>>, Map<String, Any?>> {
        if (candidateFacts.isEmpty()) {
            return Triple(emptyList(), emptyList(), mapOf("facts_after_rerank" to emptyList<List<String>>()))
        }

        val factBeforeFilter =
            JsonObject(
                mapOf(
                    "fact" to
                        JsonArray(
                            candidateFacts.map { fact ->
                                JsonArray(fact.map { JsonPrimitive(it) })
                            },
                        ),
                ),
            )

        val userPrompt =
            fillTemplate(
                oneInputTemplate,
                mapOf(
                    "question" to query,
                    "fact_before_filter" to json.encodeToString(JsonObject.serializer(), factBeforeFilter),
                ),
            )

        val messages = messageTemplate + Message(role = "user", content = userPrompt)

        return runCatching {
            val result = llmModel.infer(messages, maxOutputTokens = 512)
            val filteredFacts = parseFacts(result.response)
            val (sortedIndices, sortedFacts) =
                matchFactsToCandidates(filteredFacts, candidateFacts, candidateFactIndices)
            Triple(
                sortedIndices.take(lenAfterRerank),
                sortedFacts.take(lenAfterRerank),
                mapOf("model_response" to result.response),
            )
        }.getOrElse { e ->
            logger.warn(e) { "DSPy rerank failed." }
            Triple(
                emptyList(),
                emptyList(),
                mapOf("error" to e.message.orEmpty()),
            )
        }
    }

    private fun parseFacts(response: String): List<List<String>> {
        val header = Regex("""(?U)^\[\[ ## (\w+) ## \]\]""")
        var readingFacts = false
        var parsed = emptyList<List<String>>()
        val payload = StringBuilder()
        for (line in response.lineSequence()) {
            val field = header.find(line.trim())
            if (field != null) {
                if (readingFacts) parseFactPayload(payload.toString())?.let { parsed = it }
                readingFacts = field.groupValues[1] == "fact_after_filter"
                payload.clear()
            } else if (readingFacts) {
                payload.appendLine(line)
            }
        }
        if (readingFacts) parseFactPayload(payload.toString())?.let { parsed = it }
        return parsed
    }

    private fun parseFactPayload(payload: String): List<List<String>>? {
        val body = payload.trim()
        val parsed =
            runCatching { json.parseToJsonElement(body) }.getOrNull()
                ?: runCatching { json.parseToJsonElement(pythonFactJson(body)) }.getOrNull()
        val facts = (parsed as? JsonObject)?.get("fact") as? JsonArray ?: return null
        return facts.map { fact ->
            val values = fact as? JsonArray ?: return null
            values.map { value ->
                if (value !is JsonPrimitive || !value.isString) return null
                value.content
            }
        }
    }

    private fun fillTemplate(
        template: String,
        values: Map<String, String>,
    ): String {
        val pattern = Regex("\\{(question|fact_before_filter)\\}")
        return pattern.replace(template) { match ->
            values[match.groupValues[1]] ?: match.value
        }
    }

    private fun matchFactsToCandidates(
        filteredFacts: List<List<String>>,
        candidateFacts: List<List<String>>,
        candidateFactIndices: List<Int>,
    ): Pair<List<Int>, List<List<String>>> {
        val matches = filteredFacts.map { closestFact(it, candidateFacts) }
        return matches.map { candidateFactIndices[it] } to matches.map { candidateFacts[it] }
    }

    private fun buildTemplate(): List<Message> {
        val path = rerankDspyFilePath
        val source = path ?: "built-in DSPy prompt"
        val prompt =
            try {
                val text = if (path == null) BEST_DSPY_PROMPT_JSON else File(path).readText()
                json.parseToJsonElement(text).jsonObject
            } catch (e: Exception) {
                throw IllegalArgumentException("Cannot load reranker prompt from $source", e)
            }
        val prog = prompt["prog"] as? JsonObject ?: error("Missing 'prog' object in $source")
        val demos = prog["demos"] as? JsonArray ?: error("Missing 'prog.demos' array in $source")

        fun requiredString(
            element: JsonObject,
            key: String,
            location: String,
        ): String {
            val value = element[key] as? JsonPrimitive
            require(value != null && value.isString) { "Expected a string at '$location.$key' in $source" }
            return value.content
        }

        return buildList {
            add(Message(role = "system", content = requiredString(prog, "system", "prog")))
            for ((index, demo) in demos.withIndex()) {
                val location = "prog.demos[$index]"
                val obj = demo as? JsonObject ?: error("Expected an object at '$location' in $source")
                val question = requiredString(obj, "question", location)
                val factBefore = requiredString(obj, "fact_before_filter", location)
                val factAfter = requiredString(obj, "fact_after_filter", location)
                val user = fillTemplate(oneInputTemplate, mapOf("question" to question, "fact_before_filter" to factBefore))
                val assistant = oneOutputTemplate.replace("{fact_after_filter}", factAfter)
                add(Message(role = "user", content = user))
                add(Message(role = "assistant", content = assistant))
            }
        }
    }
}
