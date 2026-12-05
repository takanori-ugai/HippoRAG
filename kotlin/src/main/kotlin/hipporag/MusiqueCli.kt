package hipporag

import hipporag.config.BaseConfig
import hipporag.utils.RagQaResult
import hipporag.utils.applyConfigOverrides
import hipporag.utils.jsonWithDefaults
import hipporag.utils.readConfigOverrides
import hipporag.utils.stringToBool
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNames
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive
import java.io.File
import kotlin.system.exitProcess

internal fun readMusiqueSamples(
    path: String,
    limit: Int?,
): List<MusiqueSample> {
    val json = jsonWithDefaults { ignoreUnknownKeys = true }
    val file = resolveMusiqueFile(path, "input")
    if (file.extension.equals("json", ignoreCase = true)) {
        val samples = json.decodeFromString<List<MusiqueSample>>(file.readText())
        val capped = if (limit == null) samples else samples.take(limit)
        capped.forEach { it.goldAnswers() }
        return capped
    }
    return file.useLines { lines ->
        val records = lines.filter { it.isNotBlank() }
        val capped = if (limit == null) records else records.take(limit)
        capped.map { line -> json.decodeFromString<MusiqueSample>(line).also { it.goldAnswers() } }.toList()
    }
}

internal fun runSharedMusiqueIfRequested(
    parsed: MusiqueArgs,
    samples: List<MusiqueSample>,
): Boolean {
    val corpusPath = parsed.corpusPath ?: defaultMusiqueCorpusPath(parsed.inputPath) ?: return false
    val corpusFile = resolveMusiqueFile(corpusPath, "corpus")
    val json = jsonWithDefaults { ignoreUnknownKeys = true }
    val corpus = json.decodeFromString<List<MusiqueCorpusEntry>>(corpusFile.readText())
    val config = buildMusiqueConfig(parsed, sharedCorpus = true)
    val result = evaluateSharedMusique(config, corpus.map { "${it.title}\n${it.text}" }, samples)

    for (solution in result.solutions) {
        println("Answer: ${solution.answer.orEmpty()}")
        println("Gold: ${solution.goldAnswers.orEmpty()}")
    }
    println("=== Evaluation ===")
    for ((metric, value) in result.overallRetrievalResult.orEmpty() + result.overallQaResults.orEmpty()) {
        println("$metric: ${"%.4f".format(value)}")
    }
    return true
}

internal fun evaluateSharedMusique(
    config: BaseConfig,
    corpus: List<String>,
    samples: List<MusiqueSample>,
): RagQaResult {
    val rag = HippoRag(config = config)
    rag.index(corpus)
    return rag.ragQa(
        queries = samples.map { it.question },
        goldDocs = samples.map { it.goldDocs() },
        goldAnswers = samples.map { it.goldAnswers() },
    )
}

internal fun defaultMusiqueCorpusPath(inputPath: String): String? {
    val input = File(inputPath)
    if (!input.extension.equals("json", ignoreCase = true)) return null
    return input.resolveSibling("${input.nameWithoutExtension}_corpus.json").path
}

@Serializable
private data class MusiqueCorpusEntry(
    val title: String,
    val text: String,
)

internal fun buildMusiqueConfig(
    parsed: MusiqueArgs,
    sampleId: String? = null,
    sharedCorpus: Boolean = false,
): BaseConfig {
    val config = if (sampleId == null) BaseConfig(maxNewTokens = null) else BaseConfig()
    val overrides = parsed.configPath?.let { readConfigOverrides(resolveMusiqueFile(it, "config").path) }
    overrides?.let { applyConfigOverrides(config, it) }
    if (sharedCorpus) {
        if (config.dataset.isBlank()) {
            val input = File(parsed.inputPath)
            config.dataset = if (input.extension.equals("json", ignoreCase = true)) input.nameWithoutExtension else "musique"
        }
        val hasSaveDir = listOf("saveDir", "save_dir").any { key -> overrides?.get(key)?.let { it != JsonNull } == true }
        if (parsed.saveDir == null && !hasSaveDir) {
            config.saveDir = File(config.saveDir, config.dataset).path
        }
    }
    parsed.saveDir?.let { base ->
        config.saveDir =
            if (sampleId == null) {
                base
            } else {
                val sanitized = sampleId.replace(Regex("[^A-Za-z0-9._-]"), "_")
                File(base, sanitized).path
            }
    }
    parsed.llmName?.let { config.llmName = it }
    parsed.llmBaseUrl?.let { config.llmBaseUrl = it }
    parsed.embeddingName?.let { config.embeddingModelName = it }
    parsed.openieMode?.let { config.openieMode = it }
    parsed.forceIndexFromScratch?.let { config.forceIndexFromScratch = stringToBool(it) }
    parsed.forceOpenieFromScratch?.let { config.forceOpenieFromScratch = stringToBool(it) }
    parsed.rerankDspyFilePath?.let { config.rerankDspyFilePath = it }
    return config
}

internal fun resolveMusiqueFile(
    path: String,
    label: String,
): File {
    val baseDir = File(".").canonicalFile
    val file = File(path).canonicalFile
    val allowedRoots = mutableListOf(baseDir.toPath())
    if (baseDir.name == "kotlin" && File(baseDir, "build.gradle.kts").isFile) {
        allowedRoots.add(File(baseDir.parentFile, "reproduce/dataset").canonicalFile.toPath())
    }
    require(allowedRoots.any { file.toPath().startsWith(it) }) {
        "Refusing to read $label outside the working directory or repository dataset directory: ${file.path}"
    }
    require(file.isFile) {
        "Missing or invalid $label file: ${file.path}"
    }
    return file
}

@OptIn(ExperimentalSerializationApi::class)
@Serializable
internal data class MusiqueParagraph(
    val idx: Int? = null,
    val title: String? = null,
    @SerialName("paragraph_text")
    @JsonNames("text")
    val paragraphText: String,
    @SerialName("is_supporting")
    val isSupporting: Boolean? = null,
)

@Serializable
internal data class MusiqueSample(
    val id: String,
    val paragraphs: List<MusiqueParagraph>,
    val question: String,
    val answer: JsonElement,
    @SerialName("answer_aliases")
    val answerAliases: List<String> = emptyList(),
    val answerable: Boolean? = null,
) {
    fun goldAnswers(): List<String> {
        val values = if (answer is JsonArray) answer else listOf(answer)
        val answers =
            values.map { value ->
                require(value is JsonPrimitive && value.isString) { "Expected a string answer for sample $id" }
                value.content
            }
        return (answers + answerAliases).distinct()
    }

    fun goldDocs(): List<String> =
        paragraphs
            .filter { it.isSupporting != false }
            .map { "${it.title.orEmpty()}\n${it.paragraphText}" }
            .distinct()
}

internal data class MusiqueArgs(
    val inputPath: String,
    val limit: Int?,
    val parallelism: Int?,
    val configPath: String?,
    val saveDir: String?,
    val llmBaseUrl: String?,
    val llmName: String?,
    val embeddingName: String?,
    val openieMode: String?,
    val forceIndexFromScratch: String?,
    val forceOpenieFromScratch: String?,
    val rerankDspyFilePath: String?,
    val corpusPath: String? = null,
) {
    companion object {
        fun parse(args: Array<String>): MusiqueArgs {
            val map = mutableMapOf<String, String>()
            var i = 0
            while (i < args.size) {
                val key = args[i]
                if (!key.startsWith("--") || i + 1 >= args.size) {
                    val message = if (key.startsWith("--")) "Missing value for $key." else "Unexpected argument: $key."
                    usageAndExit(message)
                }
                map[key.removePrefix("--")] = args[i + 1]
                i += 2
            }

            val input = map["input"] ?: usageAndExit("Missing required --input.")
            val limit = map["limit"]?.toIntOrNull()
            val parallelism = map["parallelism"]?.toIntOrNull()

            return MusiqueArgs(
                inputPath = input,
                limit = limit,
                parallelism = parallelism,
                configPath = map["config"],
                saveDir = map["save_dir"],
                llmBaseUrl = map["llm_base_url"],
                llmName = map["llm_name"],
                embeddingName = map["embedding_name"],
                openieMode = map["openie_mode"],
                forceIndexFromScratch = map["force_index_from_scratch"],
                forceOpenieFromScratch = map["force_openie_from_scratch"],
                rerankDspyFilePath = map["rerank_dspy_file_path"],
                corpusPath = map["corpus"],
            )
        }

        private fun usageAndExit(reason: String? = null): Nothing {
            if (reason != null) {
                System.err.println(reason)
            }
            System.err.println(
                "Usage: --input <musique.json|musique.jsonl> [--corpus <corpus.json>] " +
                    "[--limit <n>] [--parallelism <n>] [--config <config.json>] " +
                    "[--save_dir outputs] [--llm_name gpt-4o-mini] [--llm_base_url <url>] " +
                    "[--embedding_name <name>] [--openie_mode online] [--force_index_from_scratch false] " +
                    "[--force_openie_from_scratch false] [--rerank_dspy_file_path <path>]\n" +
                    "JSON inputs default to a sibling <name>_corpus.json for shared-corpus evaluation. " +
                    "JSONL inputs use their sample passages unless --corpus is supplied.",
            )
            exitProcess(2)
        }
    }
}
