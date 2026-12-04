package hipporag.graph

import hipporag.utils.jsonWithDefaults
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.Contextual
import kotlinx.serialization.Serializable
import smile.math.matrix.IMatrix
import smile.math.matrix.SparseMatrix
import java.io.File
import kotlin.math.abs

/**
 * Lightweight in-memory graph with serialization support.
 *
 * @param directed whether edges are directed.
 */
class SimpleGraph(
    private val directed: Boolean,
) {
    private val logger = KotlinLogging.logger {}

    private val vertices = mutableListOf<MutableMap<String, Any>>()
    private val edges = mutableListOf<Edge>()
    private val nameToIndex = mutableMapOf<String, Int>()

    internal var hasLegacyEdges: Boolean = false
        private set

    internal fun clearLegacyEdges() {
        check(hasLegacyEdges)
        edges.clear()
        hasLegacyEdges = false
    }

    internal fun replaceSynonymyEdges(weights: Map<Pair<String, String>, Double>) {
        val synonyms =
            weights.map { (pair, weight) ->
                Edge(nameToIndex.getValue(pair.first), nameToIndex.getValue(pair.second), weight, synonym = true)
            }
        edges.removeAll { it.synonym }
        edges.addAll(synonyms)
    }

    /** Returns the number of vertices. */
    fun vcount(): Int = vertices.size

    /** Returns the number of edges. */
    fun ecount(): Int = edges.size

    /** Returns the list of vertex names (if present). */
    fun vertexNames(): List<String> = vertices.mapNotNull { it["name"]?.toString() }

    /**
     * Adds vertices using columnar [attributes], where each list element is a vertex attribute value.
     */
    fun addVertices(attributes: Map<String, List<Any>>) {
        if (attributes.isEmpty()) return
        val count = attributes.values.first().size
        require(attributes.values.all { it.size == count }) {
            "All attribute lists must have the same length ($count)"
        }
        for (i in 0 until count) {
            val attr = mutableMapOf<String, Any>()
            for ((key, values) in attributes) {
                attr[key] = values[i]
            }
            val idx = vertices.size
            vertices.add(attr)
            val name = attr["name"]?.toString()
            if (name != null) {
                require(nameToIndex[name] == null) {
                    "Duplicate vertex name '$name' at index $idx"
                }
                nameToIndex[name] = idx
            }
        }
    }

    /**
     * Adds edges between named vertices with the supplied [weights].
     */
    fun addEdges(
        edgePairs: List<Pair<String, String>>,
        weights: List<Double>,
    ) {
        require(edgePairs.size == weights.size) {
            "edgePairs size (${edgePairs.size}) must match weights size (${weights.size})"
        }
        edgePairs.zip(weights).forEach { (pair, weight) ->
            val sourceIdx = nameToIndex[pair.first]
            val targetIdx = nameToIndex[pair.second]
            if (sourceIdx != null && targetIdx != null) {
                edges.add(Edge(sourceIdx, targetIdx, weight))
            } else {
                logger.warn {
                    "Skipping edge due to unknown vertex name(s): " +
                        "source=${pair.first}, target=${pair.second}"
                }
            }
        }
    }

    /**
     * Deletes vertices by name, removing associated edges.
     */
    fun deleteVertices(names: List<String>) {
        if (names.isEmpty()) return
        val removeSet = names.toSet()
        val survivingEdges =
            edges.mapNotNull { edge ->
                val sourceName = vertices.getOrNull(edge.source)?.get("name")?.toString()
                val targetName = vertices.getOrNull(edge.target)?.get("name")?.toString()
                if (sourceName == null || targetName == null) {
                    logger.warn {
                        "Dropping edge with unnamed vertex during deleteVertices: " +
                            "sourceIndex=${edge.source}, targetIndex=${edge.target}"
                    }
                    null
                } else if (sourceName in removeSet || targetName in removeSet) {
                    null
                } else {
                    Triple(sourceName, targetName, edge)
                }
            }

        vertices.removeAll { it["name"]?.toString() in removeSet }
        edges.clear()
        nameToIndex.clear()
        vertices.forEachIndexed { idx, attrs ->
            val name = attrs["name"]?.toString()
            if (name != null) {
                nameToIndex[name] = idx
            }
        }

        for ((sourceName, targetName, edge) in survivingEdges) {
            val sourceIdx = nameToIndex[sourceName]
            val targetIdx = nameToIndex[targetName]
            if (sourceIdx != null && targetIdx != null) {
                edges.add(edge.copy(source = sourceIdx, target = targetIdx))
            }
        }
    }

    /** Returns the indexed passages that link to each indexed entity. */
    internal fun entityPassages(
        passageIds: Set<String>,
        entityIds: Set<String>,
    ): Map<String, Set<String>> {
        val passageByIndex = passageIds.mapNotNull { id -> nameToIndex[id]?.let { it to id } }.toMap()
        val entityByIndex = entityIds.mapNotNull { id -> nameToIndex[id]?.let { it to id } }.toMap()
        val passages = mutableMapOf<String, MutableSet<String>>()
        for (edge in edges) {
            val passage = passageByIndex[edge.source] ?: continue
            val entity = entityByIndex[edge.target] ?: continue
            passages.getOrPut(entity) { mutableSetOf() }.add(passage)
        }
        return passages
    }

    /**
     * Computes personalized PageRank scores for all vertices.
     *
     * @param reset per-vertex reset probabilities (unnormalized).
     * @param damping damping factor in [0, 1).
     * @param directed whether to follow edge direction during this calculation.
     */
    fun personalizedPageRank(
        reset: DoubleArray,
        damping: Double,
        directed: Boolean = this.directed,
    ): DoubleArray {
        val n = vertices.size
        if (n == 0) return DoubleArray(0)
        require(reset.size == n) { "reset size (${reset.size}) must match vertex count ($n)" }
        require(reset.all { it.isFinite() && it >= 0.0 }) { "PageRank reset weights must be finite and nonnegative" }
        require(damping >= 0.0 && damping < 1.0) { "PageRank damping must be in [0, 1)" }

        val largest = reset.max()
        val resetProb =
            if (largest == 0.0) {
                DoubleArray(n) { 1.0 / n }
            } else {
                val scaledSum = reset.sumOf { it / largest }
                DoubleArray(n) { (reset[it] / largest) / scaledSum }
            }
        if (damping == 0.0 || edges.isEmpty()) return resetProb

        // With dangling mass redistributed to the reset distribution, normalizing the solution
        // to (I - damping * P) y = resetProb gives PageRank. P has zero columns for sinks.
        val system = pageRankSystem(damping, directed)
        val solution = DoubleArray(n)
        val tolerance = 1e-13
        val maxIterations = 5_000
        // Smile BiCG keeps iterating after a non-finite residual. Bound this first attempt.
        system.solve(resetProb, solution, system.Jacobi(), tolerance, 1, 100)
        if (!satisfiesPageRankSystem(system, resetProb, solution)) {
            // BiCG can break down on a nonsymmetric system. Apply A^T A implicitly to keep it sparse.
            val transposeReset = system.tv(resetProb)
            val identity = IMatrix.Preconditioner { source, destination -> source.copyInto(destination) }
            solution.fill(0.0)
            system.square().solve(transposeReset, solution, identity, tolerance, 1, maxIterations)
            check(satisfiesPageRankSystem(system, resetProb, solution)) {
                "Smile PageRank solve did not converge (vertices=$n, damping=$damping)"
            }
        }

        for (i in solution.indices) solution[i] = solution[i].coerceAtLeast(0.0)
        val sum = solution.sum()
        check(sum.isFinite() && sum > 0.0) { "Smile PageRank solve returned invalid scores" }
        return DoubleArray(n) { solution[it] / sum }
    }

    private fun pageRankSystem(
        damping: Double,
        directed: Boolean,
    ): SparseMatrix {
        val n = vertices.size
        val transitions = Array(n) { sortedMapOf<Int, Double>() }
        for (edge in edges) {
            val weight = edge.weight
            require(weight.isFinite() && weight >= 0.0) {
                "Invalid PageRank edge weight $weight at edge ${edge.source} -> ${edge.target}. " +
                    "Rebuild the graph by running indexing again with the indexed corpus."
            }
            if (weight == 0.0) continue
            transitions[edge.source].merge(edge.target, weight, Double::plus)
            if (!directed) transitions[edge.target].merge(edge.source, weight, Double::plus)
        }

        var nonzeros = 0
        val columnPointers = IntArray(n + 1)
        for ((source, column) in transitions.withIndex()) {
            val outWeight = column.values.sum()
            require(outWeight.isFinite()) { "PageRank outgoing edge weight overflow at vertex $source" }
            column.replaceAll { _, weight -> -damping * (weight / outWeight) }
            column.merge(source, 1.0, Double::plus)
            nonzeros += column.size
            columnPointers[source + 1] = nonzeros
        }

        val rows = IntArray(nonzeros)
        val values = DoubleArray(nonzeros)
        var offset = 0
        for (column in transitions) {
            for ((row, value) in column) {
                rows[offset] = row
                values[offset] = value
                offset++
            }
        }
        return SparseMatrix(n, n, values, rows, columnPointers)
    }

    private fun satisfiesPageRankSystem(
        system: IMatrix,
        reset: DoubleArray,
        solution: DoubleArray,
    ): Boolean {
        if (solution.any { !it.isFinite() || it < -1e-10 }) return false
        val product = system.mv(solution)
        return reset.indices.sumOf { abs(product[it] - reset[it]) } <= 1e-10
    }

    /**
     * Serializes the graph into [file].
     */
    fun save(file: File) {
        val data =
            GraphData(
                directed = directed,
                vertices = vertices.map { it.toMap() },
                edges = edges.map { EdgeData(it.source, it.target, it.weight, it.synonym) },
                separatesSynonymEdges = !hasLegacyEdges,
            )
        val json = jsonWithDefaults { prettyPrint = false }
        file.writeText(json.encodeToString(GraphData.serializer(), data))
    }

    companion object {
        /**
         * Loads a [SimpleGraph] from [file].
         */
        fun load(file: File): SimpleGraph {
            val json = jsonWithDefaults { ignoreUnknownKeys = true }
            val data = json.decodeFromString(GraphData.serializer(), file.readText())
            val graph = SimpleGraph(data.directed)
            graph.hasLegacyEdges = !data.separatesSynonymEdges
            if (data.vertices.isNotEmpty()) {
                for (vertex in data.vertices) {
                    val attr = vertex.toMutableMap()
                    val idx = graph.vertices.size
                    graph.vertices.add(attr)
                    val name = attr["name"]?.toString()
                    if (name != null) {
                        require(graph.nameToIndex[name] == null) {
                            "Duplicate vertex name '$name' at index $idx"
                        }
                        graph.nameToIndex[name] = idx
                    }
                }
            }
            if (data.edges.isNotEmpty()) {
                for (edge in data.edges) {
                    if (edge.source in 0 until graph.vertices.size &&
                        edge.target in 0 until graph.vertices.size
                    ) {
                        graph.edges.add(Edge(edge.source, edge.target, edge.weight, edge.synonym))
                    }
                }
            }
            return graph
        }
    }

    private data class Edge(
        val source: Int,
        val target: Int,
        val weight: Double,
        val synonym: Boolean = false,
    )
}

/**
 * Serialized graph container.
 *
 * @property directed whether the graph is directed.
 * @property vertices vertex attribute maps.
 * @property edges edge list.
 */
@Serializable
data class GraphData(
    val directed: Boolean,
    val vertices: List<Map<String, @Contextual Any>>,
    val edges: List<EdgeData>,
    val separatesSynonymEdges: Boolean = false,
)

/**
 * Serialized edge record.
 *
 * @property source source vertex index.
 * @property target target vertex index.
 * @property weight edge weight.
 */
@Serializable
data class EdgeData(
    val source: Int,
    val target: Int,
    val weight: Double,
    val synonym: Boolean = false,
)
