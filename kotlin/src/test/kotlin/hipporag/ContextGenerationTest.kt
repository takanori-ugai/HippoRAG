package hipporag

import hipporag.config.BaseConfig
import hipporag.embeddingmodel.BaseEmbeddingModel
import hipporag.embeddingmodel.EmbeddingModelFactory
import hipporag.embeddingmodel.getEmbeddingModel
import hipporag.llm.BaseLLM
import hipporag.llm.getLlm
import hipporag.prompts.PromptTemplateManager
import hipporag.utils.LlmResult
import hipporag.utils.Message
import hipporag.utils.reasonStep
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkStatic
import io.mockk.verify
import kotlinx.serialization.json.JsonPrimitive
import java.io.File
import java.nio.file.Path
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class ContextGenerationTest {
    @Test
    fun hotpotReasoningMergesTitlesAndKeepsPreviousThoughts() {
        val model = mockk<BaseLLM>()
        val expected = "Wikipedia Title: A\nFirst\nThird\n\nWikipedia Title: B\nSecond\n\nQuestion: Q?\nThought:One. Two."
        every { model.infer(match { it.last() == Message("user", expected) }) } returns LlmResult("Next.", emptyMap())
        val thought =
            reasonStep(
                dataset = "hotpotqa_train",
                promptTemplateManager = PromptTemplateManager(emptyMap()),
                query = "Q?",
                passages = listOf("A\nFirst", "B\nSecond", "A\nThird\n"),
                thoughts = listOf("One.", "Two."),
                llmModel = model,
            )
        assertEquals("Next.", thought)
    }

    @Test
    fun benchmarkJsonUsesSiblingCorpusAndSupportsPythonSampleFormat() {
        val input = "../reproduce/dataset/sample.json"
        assertEquals("../reproduce/dataset/sample_corpus.json", defaultMusiqueCorpusPath(input))
        assertNull(defaultMusiqueCorpusPath("data/musique.jsonl"))
        val sample = readMusiqueSamples(input, limit = 1).single()
        assertEquals(1, sample.goldAnswers().size)
        assertEquals(1, sample.goldDocs().size)
        val parsed = MusiqueArgs.parse(arrayOf("--input", "data/musique.jsonl", "--corpus", "data/shared.json"))
        assertEquals("data/shared.json", parsed.corpusPath)
        assertNull(buildMusiqueConfig(parsed).maxNewTokens)
        assertEquals(2048, buildMusiqueConfig(parsed, sampleId = "legacy").maxNewTokens)
    }

    @Test
    fun explicitBenchmarkTokenLimitOverridesTheUnlimitedDefault() {
        val directory = createTempDirectory(Path.of(".")).toFile()
        try {
            val file = directory.resolve("config.json")
            val parsed = MusiqueArgs.parse(arrayOf("--input", "musique.json", "--config", file.path))
            file.writeText("""{"qa_top_k":2}""")
            assertNull(buildMusiqueConfig(parsed).maxNewTokens)
            file.writeText("""{"max_new_tokens":384}""")
            assertEquals(384, buildMusiqueConfig(parsed).maxNewTokens)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun sharedMusiqueKeepsDatasetStorageUnlessTheDirectoryIsExplicit() {
        val directory = createTempDirectory(Path.of(".")).toFile()
        try {
            val file = directory.resolve("config.json")
            val args = arrayOf("--config", file.path)
            file.writeText("""{"qa_top_k":2}""")
            for (dataset in listOf("a", "b")) {
                val parsed = MusiqueArgs.parse(args + arrayOf("--input", "$dataset.json"))
                assertEquals(File("outputs", dataset).path, buildMusiqueConfig(parsed, sharedCorpus = true).saveDir)
            }

            file.writeText("""{"save_dir":"outputs"}""")
            val parsed = MusiqueArgs.parse(args + arrayOf("--input", "a.json"))
            assertEquals("outputs", buildMusiqueConfig(parsed, sharedCorpus = true).saveDir)
            assertEquals("custom", buildMusiqueConfig(parsed.copy(saveDir = "custom"), sharedCorpus = true).saveDir)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun musiqueReadersValidateAnswersOnlyInSelectedSamples() {
        val directory = createTempDirectory(Path.of(".")).toFile()
        try {
            val invalid = """{"id":"bad","paragraphs":[],"question":"Q?","answer":null}"""
            val valid = """{"id":"good","paragraphs":[],"question":"Q?","answer":"A"}"""
            for ((extension, input) in mapOf("json" to "[$valid,$invalid]", "jsonl" to "$valid\n$invalid")) {
                val file = directory.resolve("sample.$extension").apply { writeText(input) }
                assertEquals(listOf("A"), readMusiqueSamples(file.path, limit = 1).single().goldAnswers())
                val limitedError = assertFailsWith<IllegalArgumentException> { readMusiqueSamples(file.path, limit = 2) }
                assertContains(limitedError.message.orEmpty(), "sample bad")
                val error = assertFailsWith<IllegalArgumentException> { readMusiqueSamples(file.path, limit = null) }
                assertContains(error.message.orEmpty(), "sample bad")
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun sharedMusiqueSearchesCorpusBeyondEachSamplesParagraphs() {
        val directory = createTempDirectory().toFile()
        try {
            val model = mockk<BaseEmbeddingModel>()
            val factory = mockk<EmbeddingModelFactory>()
            every { factory.create(any(), any()) } returns model
            every { model.batchEncode(any(), any(), any()) } answers {
                val texts = firstArg<List<String>>()
                Array(texts.size) { index ->
                    if (texts[index] == "A\nFirst." || texts[index] == "First?") {
                        doubleArrayOf(1.0, 0.0)
                    } else {
                        doubleArrayOf(0.0, 1.0)
                    }
                }
            }
            val qaContexts = mutableListOf<String>()
            val chat =
                object : BaseLLM {
                    override fun infer(messages: List<Message>): LlmResult {
                        val context = messages.last().content
                        qaContexts.add(context)
                        val answer = if ("First?" in context) "First" else "Second"
                        return LlmResult("Thought: done.\nAnswer: $answer\nAnswer: unwanted", emptyMap())
                    }

                    override fun inferStructured(
                        messages: List<Message>,
                        arrayField: String,
                    ): LlmResult = LlmResult("""{"$arrayField":[]}""", emptyMap())
                }
            val corpus = listOf("A\nFirst.", "B\nSecond.")
            val samples =
                listOf(
                    MusiqueSample(
                        id = "q1",
                        paragraphs = listOf(MusiqueParagraph(title = "A", paragraphText = "First.", isSupporting = true)),
                        question = "First?",
                        answer = JsonPrimitive("First"),
                    ),
                    MusiqueSample(
                        id = "q2",
                        paragraphs = listOf(MusiqueParagraph(title = "A", paragraphText = "First.", isSupporting = false)),
                        question = "Second?",
                        answer = JsonPrimitive("Second"),
                    ),
                )
            mockkStatic(::getEmbeddingModel, ::getLlm) {
                every { getEmbeddingModel() } returns factory
                every { getLlm(any()) } returns chat
                val config = BaseConfig(saveDir = directory.path, qaTopK = 1)
                val result = evaluateSharedMusique(config, corpus, samples)
                assertEquals(listOf("First", "Second"), result.solutions.map { it.answer })
                assertEquals(1.0, result.overallQaResults?.get("ExactMatch"))
                assertEquals(
                    listOf(
                        "Wikipedia Title: A\nFirst.\n\nQuestion: First?\nThought: ",
                        "Wikipedia Title: B\nSecond.\n\nQuestion: Second?\nThought: ",
                    ),
                    qaContexts,
                )
                verify(exactly = 1) { model.batchEncode(corpus, null, false) }
            }
        } finally {
            directory.deleteRecursively()
        }
    }
}
