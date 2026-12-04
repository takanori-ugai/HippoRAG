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
import hipporag.graph.SimpleGraph
import hipporag.prompts.getQueryInstruction
import hipporag.utils.retrieveKnn
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkStatic
import io.mockk.verify
import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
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

            mockkStatic(::getEmbeddingModel) {
                every { getEmbeddingModel() } returns factory
                val config = BaseConfig(saveDir = directory.path, llmProvider = "bedrock")
                val rag = StandardRag(config)
                rag.index(listOf("relevant", "other"))
                val (solutions, recall) = rag.retrieve(listOf("question"), 1, listOf(listOf("relevant")))

                assertEquals(listOf("relevant"), solutions.single().docs)
                assertEquals(1.0, recall?.get("Recall@1"))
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
    fun pageRankCanTraverseDirectedEdgesInBothDirections() {
        val graph = SimpleGraph(directed = true)
        graph.addVertices(mapOf("name" to listOf("passage", "entity")))
        graph.addEdges(listOf("passage" to "entity"), listOf(1.0))
        val reset = doubleArrayOf(0.0, 1.0)

        assertEquals(0.0, graph.personalizedPageRank(reset, 0.5)[0], absoluteTolerance = 1e-6)
        assertTrue(graph.personalizedPageRank(reset, 0.5, directed = false)[0] > 0.3)
    }
}
