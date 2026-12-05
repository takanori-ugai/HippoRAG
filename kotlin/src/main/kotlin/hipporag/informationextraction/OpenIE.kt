package hipporag.informationextraction

import hipporag.llm.BaseLLM
import hipporag.prompts.PromptTemplateManager
import hipporag.utils.EmbeddingRow
import hipporag.utils.NerRawOutput
import hipporag.utils.TripleRawOutput
import hipporag.utils.extractResponseArray
import hipporag.utils.filterInvalidTriples
import hipporag.utils.jsonWithDefaults
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.runInterruptible
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

private val openieDispatcher = Dispatchers.IO.limitedParallelism(8)

/** Common interface for OpenIE extraction implementations. */
interface OpenIEBase {
    /** Extracts named entities and triples for each row keyed by chunk ID. */
    fun batchOpenie(rows: Map<String, EmbeddingRow>): Pair<Map<String, NerRawOutput>, Map<String, TripleRawOutput>>
}

/** Online OpenIE runs NER and triple extraction in stages, with bounded concurrency within each stage. */
class OpenIE(
    private val llmModel: BaseLLM,
) : OpenIEBase {
    private val logger = KotlinLogging.logger {}
    private val templates =
        PromptTemplateManager(
            roleMapping = mapOf("system" to "system", "user" to "user", "assistant" to "assistant"),
        )
    private val json = jsonWithDefaults { ignoreUnknownKeys = true }

    override fun batchOpenie(rows: Map<String, EmbeddingRow>): Pair<Map<String, NerRawOutput>, Map<String, TripleRawOutput>> {
        val entities = parallelExtract(rows, ::ner)
        val triples = parallelExtract(rows) { id, passage -> triples(id, passage, entities.getValue(id)) }
        return entities to triples
    }

    internal fun batchOpenieSequential(rows: Map<String, EmbeddingRow>): Pair<Map<String, NerRawOutput>, Map<String, TripleRawOutput>> {
        val entities = rows.mapValues { (id, row) -> ner(id, row.content) }
        val triples = rows.mapValues { (id, row) -> triples(id, row.content, entities.getValue(id)) }
        return entities to triples
    }

    private fun ner(
        id: String,
        passage: String,
    ): NerRawOutput {
        val messages = templates.render("ner", mapOf("passage" to passage))
        return try {
            val result = llmModel.inferStructured(messages, "named_entities")
            val values = extractResponseArray(result, "named_entities", json)
            val metadata = result.metadata + ("cache_hit" to result.cacheHit)
            if (values == null) {
                logger.warn { "NER response did not contain a valid named_entities array for chunk $id" }
                NerRawOutput(id, result.response, emptyList(), metadata + ("error" to "Invalid named_entities response"))
            } else {
                NerRawOutput(id, result.response, values.mapNotNull(::nonBlankString).distinct(), metadata)
            }
        } catch (e: Exception) {
            NerRawOutput(id, null, emptyList(), extractionError(id, "NER", e))
        }
    }

    private fun triples(
        id: String,
        passage: String,
        ner: NerRawOutput,
    ): TripleRawOutput {
        if ("error" in ner.metadata) {
            return TripleRawOutput(id, null, emptyList(), mapOf("error" to "NER failed"))
        }
        val namedEntities = JsonObject(mapOf("named_entities" to JsonArray(ner.uniqueEntities.map(::JsonPrimitive))))
        val messages =
            templates.render("triple_extraction", mapOf("passage" to passage, "named_entity_json" to namedEntities.toString()))
        return try {
            val result = llmModel.inferStructured(messages, "triples")
            val values = extractResponseArray(result, "triples", json)
            val metadata = result.metadata + ("cache_hit" to result.cacheHit)
            if (values == null) {
                logger.warn { "Triple extraction response did not contain a valid triples array for chunk $id" }
                TripleRawOutput(id, result.response, emptyList(), metadata + ("error" to "Invalid triples response"))
            } else {
                val triples = values.mapNotNull { (it as? JsonArray)?.mapNotNull(::nonBlankString) }
                TripleRawOutput(id, result.response, filterInvalidTriples(triples), metadata)
            }
        } catch (e: Exception) {
            TripleRawOutput(id, null, emptyList(), extractionError(id, "Triple extraction", e))
        }
    }

    private fun extractionError(
        id: String,
        operation: String,
        error: Exception,
    ): Map<String, String> {
        if (error is CancellationException || error is InterruptedException) throw error
        logger.warn(error) { "$operation failed for chunk $id" }
        return mapOf("error" to error.message.orEmpty())
    }

    private fun nonBlankString(value: JsonElement): String? {
        val primitive = value as? JsonPrimitive ?: return null
        return if (primitive.isString) primitive.content.trim().ifEmpty { null } else null
    }

    private fun <T> parallelExtract(
        rows: Map<String, EmbeddingRow>,
        extract: (String, String) -> T,
    ): Map<String, T> =
        runBlocking {
            rows.entries
                .map { (id, row) ->
                    async(openieDispatcher) { id to runInterruptible { extract(id, row.content) } }
                }.awaitAll()
                .toMap()
        }
}

/** Sequential two-stage OpenIE used by offline-mode adapters. */
open class OfflineOpenIEBase(
    llmModel: BaseLLM,
) : OpenIEBase {
    private val extractor = OpenIE(llmModel)

    override fun batchOpenie(rows: Map<String, EmbeddingRow>): Pair<Map<String, NerRawOutput>, Map<String, TripleRawOutput>> =
        extractor.batchOpenieSequential(rows)
}

class VllmOfflineOpenIE(
    llmModel: BaseLLM,
) : OfflineOpenIEBase(llmModel)

class TransformersOfflineOpenIE(
    llmModel: BaseLLM,
) : OfflineOpenIEBase(llmModel)
