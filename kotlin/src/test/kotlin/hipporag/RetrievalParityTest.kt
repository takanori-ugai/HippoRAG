package hipporag

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.output.Response
import hipporag.config.BaseConfig
import hipporag.embeddingmodel.BaseEmbeddingModel
import hipporag.embeddingmodel.EmbeddingModelFactory
import hipporag.embeddingmodel.LangChainEmbeddingModel
import hipporag.embeddingmodel.getEmbeddingModel
import hipporag.embeddingstore.EmbeddingStore
import hipporag.graph.SimpleGraph
import hipporag.llm.BaseLLM
import hipporag.llm.getLlm
import hipporag.prompts.getQueryInstruction
import hipporag.utils.LlmResult
import hipporag.utils.Message
import hipporag.utils.parseTripleString
import hipporag.utils.retrieveKnn
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkStatic
import io.mockk.verify
import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class RetrievalParityTest {
    @Test
    fun nearestNeighborsAreOrderedByDecreasingSimilarity() {
        val vectors = arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.8, 0.6), doubleArrayOf(0.0, 1.0))
        val (neighbors, scores) =
            retrieveKnn(
                queryIds = listOf("query"),
                keyIds = listOf("self", "similar", "dissimilar"),
                queryVecs = arrayOf(vectors[0]),
                keyVecs = vectors,
                k = 3,
            ).getValue("query")

        assertEquals(listOf("self", "similar", "dissimilar"), neighbors)
        assertEquals(0.8, scores[1], absoluteTolerance = 1e-10)
    }

    @Test
    fun batchesKeepGlobalNeighborsAndScoreZeroVectorsCorrectly() {
        val queryVectors = arrayOf(doubleArrayOf(3.0, 0.0), doubleArrayOf(0.0, 0.0), doubleArrayOf(0.0, 1.0))
        val keyVectors =
            arrayOf(
                doubleArrayOf(0.0, -1.0),
                doubleArrayOf(0.0, 0.0),
                doubleArrayOf(4.0, 0.0),
                doubleArrayOf(0.0, 5.0),
                doubleArrayOf(6.0, 0.0),
            )
        val queryIds = listOf("x", "zero", "y")
        val keyIds = listOf("negative-y", "origin", "first-x", "positive-y", "second-x")
        val expected =
            mapOf(
                "x" to (listOf("first-x", "second-x") to listOf(1.0, 1.0)),
                "zero" to (listOf("negative-y", "origin") to listOf(0.0, 0.0)),
                "y" to (listOf("positive-y", "origin") to listOf(1.0, 0.0)),
            )

        for ((queryBatchSize, keyBatchSize) in listOf(1 to 1, 2 to 2, 10 to 10)) {
            val neighbors = retrieveKnn(queryIds, keyIds, queryVectors, keyVectors, 2, queryBatchSize, keyBatchSize)
            assertEquals(expected, neighbors)
        }
    }

    @Test
    fun embeddingAdapterBatchesUnmodifiedInputWhenInstructionsAreDisabled() {
        val model = mockk<EmbeddingModel>()
        val requests = mutableListOf<List<TextSegment>>()
        every { model.embedAll(capture(requests)) } answers {
            Response.from(firstArg<List<TextSegment>>().map { Embedding.from(floatArrayOf(it.text().length.toFloat())) })
        }
        val adapter = LangChainEmbeddingModel(model, batchSize = 2, includeInstruction = false)

        val embeddings = adapter.batchEncode(listOf("a", "bb", "ccc"), instruction = "Find passages")

        assertEquals(listOf(listOf("a", "bb"), listOf("ccc")), requests.map { batch -> batch.map { it.text() } })
        assertEquals(listOf(1.0, 2.0, 3.0), embeddings.map { it.single() })
    }

    @Test
    fun standardRagIndexesAndRetrievesUsingOnlyPassageEmbeddings() {
        val directory = createTempDirectory().toFile()
        try {
            val model = mockk<BaseEmbeddingModel>()
            val factory = mockk<EmbeddingModelFactory>()
            every { factory.create(any(), any()) } returns model
            every { model.batchEncode(listOf("relevant", "other"), null, false) } returns
                arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))
            every { model.batchEncode(listOf("question"), getQueryInstruction("query_to_passage"), true) } returns
                arrayOf(doubleArrayOf(1.0, 0.0))
            every { model.batchEncode(listOf("tie"), getQueryInstruction("query_to_passage"), true) } returns
                arrayOf(doubleArrayOf(1.0, 1.0))

            mockkStatic(::getEmbeddingModel) {
                every { getEmbeddingModel() } returns factory
                val config = BaseConfig(saveDir = directory.path, llmProvider = "bedrock")
                val rag = StandardRag(config)
                rag.index(listOf("relevant", "other"))
                val (solutions, recall) = rag.retrieve(listOf("question"), 1, listOf(listOf("relevant")))

                assertEquals(listOf("relevant"), solutions.single().docs)
                assertEquals(1.0, recall?.get("Recall@1"))
                val (tied, _) = rag.retrieve(listOf("tie"))
                assertEquals(listOf("other", "relevant"), tied.single().docs)
                val workspace = directory.listFiles()!!.single()
                assertEquals(listOf("chunk_embeddings"), workspace.listFiles()!!.map(File::getName))

                rag.delete(listOf("relevant"))
                val reopened = StandardRag(config)
                val (remaining, _) = reopened.retrieve(listOf("question"))
                assertEquals(listOf("other"), remaining.single().docs)
                verify(exactly = 0) { model.batchEncode(any(), getQueryInstruction("query_to_fact"), any()) }
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun cachedEmbeddingsHonorNormalizationWithoutReencoding() {
        val directory = createTempDirectory().toFile()
        try {
            val model = mockk<BaseEmbeddingModel>()
            every { model.batchEncode(listOf("passage"), null, false) } returns arrayOf(doubleArrayOf(3.0, 4.0))
            val store = EmbeddingStore(model, directory.path, "chunk", normalizeEmbeddings = true)
            store.insertStrings(listOf("passage"))
            val id = store.getHashId("passage")
            assertContentEquals(doubleArrayOf(0.6, 0.8), store.getEmbedding(id))
            val reopened = EmbeddingStore(null, directory.path, "chunk", normalizeEmbeddings = true)
            assertContentEquals(doubleArrayOf(0.6, 0.8), reopened.getEmbeddings(listOf(id)).single())
            val raw = EmbeddingStore(null, directory.path, "chunk", normalizeEmbeddings = false)
            assertContentEquals(doubleArrayOf(3.0, 4.0), raw.getEmbedding(id))
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun factStoragePreservesEmptyFields() {
        val triple = listOf("", "visited", "")
        assertEquals(triple, parseTripleString(triple.toString()))
        assertEquals(triple, parseTripleString("('', 'visited', '')"))
    }

    @Test
    fun entityPassagesSurviveReloadAndIncrementalChanges() {
        val directory = createTempDirectory().toFile()
        try {
            val file = File(directory, "graph.json")
            val graph = SimpleGraph(directed = false)
            graph.addVertices(mapOf("name" to listOf("existing", "alpha", "beta")))
            graph.addEdges(listOf("existing" to "alpha", "existing" to "beta"), listOf(1.0, 1.0))
            graph.save(file)

            val reopened = SimpleGraph.load(file)
            reopened.addVertices(mapOf("name" to listOf("new")))
            reopened.addEdges(listOf("new" to "alpha", "alpha" to "beta"), listOf(1.0, 1.0))
            val indexedEntities = setOf("alpha", "beta")
            val expected = mapOf("alpha" to setOf("existing", "new"), "beta" to setOf("existing"))
            assertEquals(expected, reopened.entityPassages(setOf("existing", "new"), indexedEntities))

            reopened.deleteVertices(listOf("new"))
            val remaining = mapOf("alpha" to setOf("existing"), "beta" to setOf("existing"))
            assertEquals(remaining, reopened.entityPassages(setOf("existing"), indexedEntities))
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun graphSearchWeightsMatchAfterIncrementalIndexingAndReload() {
        val directory = createTempDirectory().toFile()
        try {
            val model = mockk<BaseEmbeddingModel>()
            val factory = mockk<EmbeddingModelFactory>()
            every { factory.create(any(), any()) } returns model
            every { model.batchEncode(any(), any(), any()) } answers {
                val texts = firstArg<List<String>>()
                Array(texts.size) { index ->
                    if (texts[index] == "first passage") doubleArrayOf(0.0, 1.0) else doubleArrayOf(1.0, 0.0)
                }
            }
            val llm =
                object : BaseLLM {
                    override fun infer(messages: List<Message>): LlmResult =
                        LlmResult(
                            "[[ ## fact_after_filter ## ]]\n" +
                                """{"fact":[["alpha","knows","beta"],["alpha","knows","gamma"]]}""",
                            emptyMap(),
                        )

                    override fun inferStructured(
                        messages: List<Message>,
                        arrayField: String,
                    ): LlmResult {
                        val name = if (messages.last().content.contains("first passage")) "beta" else "gamma"
                        val response =
                            if (arrayField == "named_entities") {
                                """{"named_entities":["alpha","$name"]}"""
                            } else {
                                """{"triples":[["alpha","knows","$name"]]}"""
                            }
                        return LlmResult(response, emptyMap())
                    }
                }
            mockkStatic(::getEmbeddingModel, ::getLlm) {
                every { getEmbeddingModel() } returns factory
                every { getLlm(any()) } returns llm
                val config = BaseConfig(saveDir = directory.path, synonymyEdgeSimThreshold = 0.8)
                val documents = listOf("first passage", "second passage")
                val full = HippoRag(config.copy(saveDir = File(directory, "full").path))
                full.index(documents)
                val incremental = HippoRag(config.copy(saveDir = File(directory, "incremental").path))
                incremental.index(documents.take(1))
                val firstDpr = incremental.retrieveDpr(listOf("question")).first
                val repeatedDpr = incremental.retrieveDpr(listOf("question")).first
                assertEquals(firstDpr.single().docs, repeatedDpr.single().docs)
                verify(exactly = 1) { model.batchEncode(listOf("question"), getQueryInstruction("query_to_passage"), any()) }
                verify(exactly = 0) { model.batchEncode(listOf("question"), getQueryInstruction("query_to_fact"), any()) }

                incremental.retrieve(listOf("question"))
                incremental.index(documents.drop(1))
                val reopened = HippoRag(incremental.globalConfig)

                val (fullResults, _) = full.retrieve(listOf("question"))
                val expected = fullResults.single()
                for (rag in listOf(incremental, reopened)) {
                    val (results, _) = rag.retrieve(listOf("question"))
                    val actual = results.single()
                    assertEquals(expected.docs, actual.docs)
                    for ((a, b) in expected.docScores!!.zip(actual.docScores!!)) {
                        assertEquals(a, b, absoluteTolerance = 1e-9)
                    }
                }
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun sparsePageRankMatchesPrpackWithParallelEdgesAndAnIsolatedNode() {
        val graph = SimpleGraph(directed = false)
        graph.addVertices(mapOf("name" to listOf("a", "b", "c", "isolated")))
        graph.addEdges(listOf("a" to "b", "a" to "b", "b" to "c"), listOf(1.0, 2.0, 4.0))
        val reset = doubleArrayOf(7.0, 0.0, 0.0, 3.0)

        // Reference scores from igraph 0.11.8, with PRPACK and undirected traversal.
        val reference =
            mapOf(
                0.5 to doubleArrayOf(0.4705882352941177, 0.27450980392156865, 0.0784313725490196, 0.17647058823529416),
                0.99 to doubleArrayOf(0.2201333838466872, 0.49536444670007224, 0.28023474413318367, 0.0042674253200569),
            )
        for ((damping, expected) in reference) {
            val scores = graph.personalizedPageRank(reset, damping)
            assertEquals(1.0, scores.sum(), absoluteTolerance = 1e-12)
            for (index in expected.indices) {
                assertEquals(expected[index], scores[index], absoluteTolerance = 1e-12)
            }
        }
    }

    @Test
    fun sparsePageRankRecoversFromBicgBreakdown() {
        val graph = SimpleGraph(directed = true)
        graph.addVertices(mapOf("name" to listOf("a", "b", "sink", "c")))
        graph.addEdges(listOf("a" to "sink", "b" to "sink", "c" to "b"), listOf(3.0, 3.0, 1.0))

        val scores = graph.personalizedPageRank(doubleArrayOf(0.0, 1.0, 0.0, 0.0), 0.99)
        val expected = doubleArrayOf(0.0, 1.0 / 1.99, 0.99 / 1.99, 0.0)
        for (index in expected.indices) {
            assertEquals(expected[index], scores[index], absoluteTolerance = 1e-12)
        }
    }

    @Test
    fun pageRankCanTraverseDirectedEdgesInBothDirections() {
        val graph = SimpleGraph(directed = true)
        graph.addVertices(mapOf("name" to listOf("passage", "entity")))
        graph.addEdges(listOf("passage" to "entity"), listOf(1.0))
        val reset = doubleArrayOf(0.0, 1.0)

        assertEquals(0.0, graph.personalizedPageRank(reset, 0.5)[0], absoluteTolerance = 1e-6)
        assertTrue(graph.personalizedPageRank(reset, 0.5, directed = false)[0] > 0.3)
    }
}
