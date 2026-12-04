package hipporag.utils

import java.util.PriorityQueue

private data class Neighbor(
    val keyIndex: Int,
    val score: Double,
)

private val worstFirst = compareBy<Neighbor> { it.score }.thenByDescending { it.keyIndex }

/**
 * Returns up to [k] nearest neighbors per query, ordered by decreasing cosine similarity.
 */
@JvmOverloads
fun retrieveKnn(
    queryIds: List<String>,
    keyIds: List<String>,
    queryVecs: Array<DoubleArray>,
    keyVecs: Array<DoubleArray>,
    k: Int,
    queryBatchSize: Int = 1000,
    keyBatchSize: Int = 10000,
): Map<String, Pair<List<String>, List<Double>>> = batchedKnn(queryIds, keyIds, queryVecs, keyVecs, k, queryBatchSize, keyBatchSize).toMap()

/** Keeps only one query batch's top-k candidates in memory during graph construction. */
internal fun batchedKnn(
    queryIds: List<String>,
    keyIds: List<String>,
    queryVecs: Array<DoubleArray>,
    keyVecs: Array<DoubleArray>,
    k: Int,
    queryBatchSize: Int,
    keyBatchSize: Int,
): Sequence<Pair<String, Pair<List<String>, List<Double>>>> {
    require(queryIds.size == queryVecs.size) { "queryIds and queryVecs must have the same size" }
    require(keyIds.size == keyVecs.size) { "keyIds and keyVecs must have the same size" }
    require(queryBatchSize > 0 && keyBatchSize > 0) { "KNN batch sizes must be positive" }
    require(k >= 0) { "KNN top-k must be nonnegative" }

    if (queryVecs.isEmpty() || keyVecs.isEmpty()) return emptySequence()
    if (k == 0) return queryIds.asSequence().map { it to (emptyList<String>() to emptyList<Double>()) }

    val dimension = keyVecs.first().size
    require(keyVecs.all { it.size == dimension } && queryVecs.all { it.size == dimension }) {
        "KNN query and key vectors must have the same dimension"
    }

    return sequence {
        val keys = keyVecs.map(::normalizeVector)
        val limit = minOf(k, keys.size)
        for (queryStart in queryVecs.indices step queryBatchSize) {
            val queryEnd = queryStart + minOf(queryBatchSize, queryVecs.size - queryStart)
            val queries =
                (queryStart until queryEnd).map { idx ->
                    if (queryVecs === keyVecs) keys[idx] else normalizeVector(queryVecs[idx])
                }
            val topNeighbors = List(queries.size) { PriorityQueue(worstFirst) }

            for (keyStart in keys.indices step keyBatchSize) {
                val keyEnd = keyStart + minOf(keyBatchSize, keys.size - keyStart)
                for ((index, query) in queries.withIndex()) {
                    val neighbors = topNeighbors[index]
                    for (keyIndex in keyStart until keyEnd) {
                        val score = dotProduct(query, keys[keyIndex])
                        // Keys are visited in input order, so a later equal score cannot displace an earlier one.
                        if (neighbors.size < limit) {
                            neighbors.add(Neighbor(keyIndex, score))
                        } else if (score.compareTo(neighbors.peek().score) > 0) {
                            neighbors.poll()
                            neighbors.add(Neighbor(keyIndex, score))
                        }
                    }
                }
            }

            for ((index, neighbors) in topNeighbors.withIndex()) {
                val ordered = neighbors.sortedWith(worstFirst.reversed())
                yield(queryIds[queryStart + index] to (ordered.map { keyIds[it.keyIndex] } to ordered.map { it.score }))
            }
        }
    }
}

private fun dotProduct(
    query: DoubleArray,
    key: DoubleArray,
): Double {
    var score = 0.0
    for (i in query.indices) {
        score += query[i] * key[i]
    }
    return score
}
