package hipporag.rerank

import kotlinx.serialization.json.JsonPrimitive

private val pythonTokens =
    Regex("""[rR]?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|#[^\r\n]*|[()]|,(?=(?:\s|#[^\r\n]*+)*[\]})])""")
private val escapes = Regex("""\\(?:x[\da-fA-F]{2}|u[\da-fA-F]{4}|U[\da-fA-F]{8}|[0-7]{1,3}|.)""")

/** Converts Python-style strings, including adjacent literals, in DSPy's fact output. */
internal fun pythonFactJson(input: String): String =
    buildString {
        var cursor = 0
        var adjacent: StringBuilder? = null

        fun flushStrings() {
            adjacent?.let { append(JsonPrimitive(it.toString())) }
            adjacent = null
        }

        for (token in pythonTokens.findAll(input)) {
            val gap = input.substring(cursor, token.range.first)
            cursor = token.range.last + 1
            if (gap.isNotBlank()) {
                flushStrings()
                append(gap)
            }
            when (token.value.first()) {
                '"', '\'', 'r', 'R' -> {
                    val strings = adjacent ?: StringBuilder().also { adjacent = it }
                    val literal = token.value
                    val raw = literal.first().equals('r', ignoreCase = true)
                    strings.append(if (raw) literal.substring(2, literal.lastIndex) else decodeLiteral(literal))
                }

                '#' -> {
                    continue
                }

                else -> {
                    flushStrings()
                    when (token.value) {
                        "(" -> append('[')
                        ")" -> append(']')
                        else -> Unit
                    }
                }
            }
        }
        flushStrings()
        append(input.substring(cursor))
    }

private fun decodeLiteral(literal: String): String =
    escapes.replace(literal.substring(1, literal.lastIndex)) { match ->
        val escape = match.value.drop(1)
        when (escape) {
            "a" -> "\u0007"
            "b" -> "\b"
            "f" -> "\u000c"
            "n" -> "\n"
            "r" -> "\r"
            "t" -> "\t"
            "v" -> "\u000b"
            "\\", "'", "\"" -> escape
            else -> decodeNumericEscape(escape) ?: match.value
        }
    }

private fun decodeNumericEscape(escape: String): String? {
    val codePoint =
        when (escape.first()) {
            'x', 'u', 'U' -> escape.drop(1).toIntOrNull(16)
            in '0'..'7' -> escape.toIntOrNull(8)
            else -> null
        } ?: return null
    return if (Character.isValidCodePoint(codePoint)) String(Character.toChars(codePoint)) else null
}

internal fun closestFact(
    generated: List<String>,
    candidates: List<List<String>>,
): Int {
    val target = generated.joinToString(", ", "[", "]", transform = ::pythonString).codePoints().toArray()
    val matcher = SequenceMatcher(target)
    var bestIndex = -1
    var bestScore = -1.0
    var best = IntArray(0)
    for ((index, fact) in candidates.withIndex()) {
        val suffix = if (fact.size == 1) ",)" else ")"
        val text = fact.joinToString(", ", "(", suffix, transform = ::pythonString).codePoints().toArray()
        val score = matcher.similarity(text)
        if (score > bestScore || (score == bestScore && compareCodePoints(text, best) > 0)) {
            bestIndex = index
            bestScore = score
            best = text
        }
    }
    check(bestIndex >= 0) { "Expected at least one candidate fact" }
    return bestIndex
}

private fun compareCodePoints(
    left: IntArray,
    right: IntArray,
): Int {
    for (index in 0 until minOf(left.size, right.size)) {
        if (left[index] != right[index]) return left[index].compareTo(right[index])
    }
    return left.size.compareTo(right.size)
}

private fun pythonString(value: String): String {
    val quote = if ('\'' in value && '"' !in value) '"' else '\''
    return buildString {
        append(quote)
        value.codePoints().forEach { point ->
            when (point) {
                quote.code, '\\'.code -> append('\\').appendCodePoint(point)
                '\n'.code -> append("\\n")
                '\r'.code -> append("\\r")
                '\t'.code -> append("\\t")
                else -> if (isPrintable(point)) appendCodePoint(point) else append(pythonEscape(point))
            }
        }
        append(quote)
    }
}

private fun isPrintable(point: Int): Boolean =
    point == ' '.code ||
        Character.getType(point) !in nonPrintableCategories

private val nonPrintableCategories =
    setOf(
        Character.CONTROL.toInt(),
        Character.FORMAT.toInt(),
        Character.SURROGATE.toInt(),
        Character.PRIVATE_USE.toInt(),
        Character.UNASSIGNED.toInt(),
        Character.LINE_SEPARATOR.toInt(),
        Character.PARAGRAPH_SEPARATOR.toInt(),
        Character.SPACE_SEPARATOR.toInt(),
    )

private fun pythonEscape(point: Int): String =
    when {
        point <= 0xff -> "\\x" + point.toString(16).padStart(2, '0')
        point <= 0xffff -> "\\u" + point.toString(16).padStart(4, '0')
        else -> "\\U" + point.toString(16).padStart(8, '0')
    }

private data class MatchRange(
    val a: IntRange,
    val b: IntRange,
)

/** Ratio of code points in the matching blocks selected by difflib.SequenceMatcher. */
private class SequenceMatcher(
    private val b: IntArray,
) {
    private val positions = b.indices.groupBy { b[it] }.filterValues { b.size < 200 || it.size <= b.size / 100 + 1 }

    fun similarity(a: IntArray): Double {
        val pending = ArrayDeque<MatchRange>()
        pending.add(MatchRange(a.indices, b.indices))
        var matched = 0

        while (pending.isNotEmpty()) {
            val (left, right) = pending.removeLast()
            var aStart = left.first
            var bStart = right.first
            var length = 0
            var previous = emptyMap<Int, Int>()
            for (i in left) {
                val current = mutableMapOf<Int, Int>()
                for (j in positions[a[i]].orEmpty()) {
                    if (j !in right) continue
                    val size = (previous[j - 1] ?: 0) + 1
                    current[j] = size
                    if (size > length) {
                        aStart = i - size + 1
                        bStart = j - size + 1
                        length = size
                    }
                }
                previous = current
            }

            while (aStart > left.first && bStart > right.first && a[aStart - 1] == b[bStart - 1]) {
                aStart--
                bStart--
                length++
            }
            while (aStart + length <= left.last && bStart + length <= right.last && a[aStart + length] == b[bStart + length]) {
                length++
            }
            if (length == 0) continue

            matched += length
            if (left.first < aStart && right.first < bStart) {
                pending.add(MatchRange(left.first until aStart, right.first until bStart))
            }
            if (aStart + length <= left.last && bStart + length <= right.last) {
                pending.add(MatchRange(aStart + length..left.last, bStart + length..right.last))
            }
        }
        return 2.0 * matched / (a.size + b.size)
    }
}
