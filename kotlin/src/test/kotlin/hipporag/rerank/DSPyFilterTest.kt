package hipporag.rerank

import hipporag.llm.BaseLLM
import hipporag.utils.LlmResult
import io.mockk.every
import io.mockk.mockk
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class DSPyFilterTest {
    @Test
    fun testRerankEmptyFacts() {
        val llmModel = mockk<BaseLLM>()
        val filter = DSPyFilter(llmModel)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = emptyList(),
                candidateFactIndices = emptyList(),
                lenAfterRerank = 5,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankWithValidResponse() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = factResponse("""{"fact": [["A", "relates", "B"], ["C", "knows", "D"]]}"""),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
                listOf("E", "sees", "F"),
            )
        val candidateIndices = listOf(0, 1, 2)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertEquals(listOf(0, 1), indices)
        assertEquals(candidateFacts.take(2), facts)
    }

    @Test
    fun testRerankWithMalformedResponse() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = "invalid json",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankLimitResults() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = factResponse("""{"fact": [["A", "relates", "B"], ["C", "knows", "D"], ["E", "sees", "F"]]}"""),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
                listOf("E", "sees", "F"),
            )
        val candidateIndices = listOf(0, 1, 2)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 1,
            )

        assertEquals(listOf(0), indices)
        assertEquals(candidateFacts.take(1), facts)
    }

    @Test
    fun testRerankWithException() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } throws RuntimeException("Model error")

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
        assertTrue(metadata.containsKey("error"))
    }

    @Test
    fun testRerankPartialMatch() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = factResponse("""{"fact": [["A", "relates", "B"]]}"""),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 5,
            )

        assertTrue(indices.isNotEmpty())
        assertTrue(facts.isNotEmpty())
        assertTrue(facts.contains(listOf("A", "relates", "B")))
    }

    @Test
    fun testRerankFuzzyMatching() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = factResponse("""{"fact": [["a", "relates", "b"]]}"""),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isNotEmpty())
        assertTrue(facts.isNotEmpty())
    }

    @Test
    fun reranksPythonLiteralsFromTheOutputFieldWithSequenceMatching() {
        val llm = mockk<BaseLLM>()
        every { llm.infer(any(), 512) } returns
            LlmResult(
                response =
                    """
                    [[ ## fact_before_filter ## ]]
                    {"fact": [["grace", "saw", "paris"]]}
                    [[ ## fact_after_filter ## ]]
                    {'fact': [('adl', 'visit', 'londn'), ('adl', 'visit', 'londn'), ('', 'visited', 'rome'),],}
                    [[ ## completed ## ]]
                    """.trimIndent(),
                metadata = emptyMap(),
            )
        val candidates = listOf(listOf("ada", "visited", "london"), listOf("grace", "saw", "paris"), listOf("", "visited", "rome"))
        val (indices, facts) = DSPyFilter(llm).rerank("Where did Ada visit?", candidates, listOf(5, 6, 7), 5)

        assertEquals(listOf(5, 5, 7), indices)
        assertEquals(listOf(candidates[0], candidates[0], candidates[2]), facts)
    }

    @Test
    fun reranksRawStringsAndTrailingCommasBeforeComments() {
        val model = mockk<BaseLLM>()
        val response =
            """
            {'fact': [(r'C:\tmp', 'is', 'folder', # closing ) inside the comment
            ), # closing ] inside the comment
            ], # closing } inside the comment
            }
            """.trimIndent()
        every { model.infer(any(), 512) } returns LlmResult(factResponse(response), emptyMap())
        val rawFact = listOf("C:\\tmp", "is", "folder")
        val escapedFact = listOf("C:\tmp", "is", "folder")

        val (indices, facts) = DSPyFilter(model).rerank("Q", listOf(rawFact, escapedFact), listOf(3, 4), 1)
        assertEquals(listOf(3), indices)
        assertEquals(listOf(rawFact), facts)
    }

    @Test
    fun customPromptMustExistAndContainACompleteTemplate() {
        val directory = createTempDirectory().toFile()
        try {
            val model = mockk<BaseLLM>()
            val missing = directory.resolve("missing.json")
            val error = assertFailsWith<IllegalArgumentException> { DSPyFilter(model, missing.path) }
            assertTrue(error.message.orEmpty().contains(missing.path))

            val malformed = directory.resolve("malformed.json").apply { writeText("{") }
            assertFailsWith<IllegalArgumentException> { DSPyFilter(model, malformed.path) }

            val incomplete =
                directory.resolve("incomplete.json").apply {
                    writeText("""{"prog":{"system":"Custom system","demos":[{"question":"Example"}]}}""")
                }
            val incompleteError = assertFailsWith<IllegalArgumentException> { DSPyFilter(model, incomplete.path) }
            assertTrue(incompleteError.message.orEmpty().contains("fact_before_filter"))

            val valid = directory.resolve("valid.json").apply { writeText("""{"prog":{"system":"Custom system","demos":[]}}""") }
            every { model.infer(match { it.first().content == "Custom system" }, 512) } returns
                LlmResult(factResponse("""{"fact":[["A","relates","B"]]}"""), emptyMap())
            val (indices, _) = DSPyFilter(model, valid.path).rerank("Q", listOf(listOf("A", "relates", "B")), listOf(3), 1)
            assertEquals(listOf(3), indices)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rerankerUsesPythonSectionAndValidationSemantics() {
        val model = mockk<BaseLLM>()
        val filter = DSPyFilter(model)
        val candidates = listOf(listOf("ada", "visited", "london"), listOf("grace", "visited", "paris"))
        val sample = """{"fact":[["ada","visited","london"]]}"""
        val inputs =
            mapOf(
                sample to emptyList(),
                factResponse("""{"fact":[["ada","visited","london"],42]}""") to emptyList(),
                factResponse("""{"fact":[["ada","visited"]]}""") to listOf(3),
                factResponse("""{'fact': [['a' 'da', 'visited', 'lon' "don"]]}""") to listOf(3),
                (factResponse(sample) + "\n" + factResponse("invalid")) to listOf(3),
            )
        for ((response, expected) in inputs) {
            every { model.infer(any(), 512) } returns LlmResult(response, emptyMap())
            val (indices, _) = filter.rerank("Q", candidates, listOf(3, 4), 2)
            assertEquals(expected, indices, response)
        }
    }

    @Test
    fun sequenceMatchingUsesUnicodeCodePoints() {
        val facts = listOf(listOf("dabaac", "dcdd", "cacacd"), listOf("abacbb", "bcadc", "bb"), listOf("d", "ca", "abbdca"))
        val answer = listOf("adc😀😀😀dbaddd", "abdabd😀", "dcaccd")
        assertEquals(2, closestFact(answer, facts))
    }

    @Test
    fun testRerankWithEmptyJsonResponse() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = factResponse("""{"fact": []}"""),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankPreservesOrder() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any(), 512) } returns
            LlmResult(
                response = factResponse("""{"fact": [["C", "knows", "D"], ["A", "relates", "B"]]}"""),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertEquals(listOf(1, 0), indices)
        assertEquals(candidateFacts.reversed(), facts)
    }
}

private fun factResponse(body: String): String = "[[ ## fact_after_filter ## ]]\n$body\n[[ ## completed ## ]]"
