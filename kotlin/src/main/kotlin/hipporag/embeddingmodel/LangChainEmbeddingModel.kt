package hipporag.embeddingmodel

import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.embedding.EmbeddingModel
import hipporag.utils.normalizeVector

/**
 * Adapter that exposes a LangChain4j [EmbeddingModel] as a [BaseEmbeddingModel].
 */
class LangChainEmbeddingModel(
    private val model: EmbeddingModel,
    private val batchSize: Int = 16,
    private val includeInstruction: Boolean = true,
) : BaseEmbeddingModel {
    init {
        require(batchSize > 0) { "Embedding batch size must be positive" }
    }

    /**
     * Encodes [texts] using the underlying LangChain4j model.
     */
    override fun batchEncode(
        texts: List<String>,
        instruction: String?,
        norm: Boolean,
    ): Array<DoubleArray> {
        val vectors = ArrayList<DoubleArray>(texts.size)
        for (batch in texts.chunked(batchSize)) {
            val segments =
                batch.map { text ->
                    val input = if (includeInstruction && instruction != null) "$instruction $text" else text
                    TextSegment.from(input)
                }
            val embeddings = model.embedAll(segments).content()
            check(embeddings.size == batch.size) {
                "Embedding model returned ${embeddings.size} embeddings for ${batch.size} texts"
            }
            for (embedding in embeddings) {
                val vector = embedding.vector()
                val asDouble = DoubleArray(vector.size) { idx -> vector[idx].toDouble() }
                vectors.add(if (norm) normalizeVector(asDouble) else asDouble)
            }
        }
        return vectors.toTypedArray()
    }
}
