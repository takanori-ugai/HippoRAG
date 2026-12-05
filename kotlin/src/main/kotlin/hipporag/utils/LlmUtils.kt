package hipporag.utils

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.serialization.json.Json
import kotlin.math.min
import kotlin.random.Random

/**
 * Filters duplicate or malformed triples to unique 3-item lists.
 */
fun filterInvalidTriples(triples: List<List<String>>): List<List<String>> {
    val uniqueTriples = mutableSetOf<List<String>>()
    val validTriples = mutableListOf<List<String>>()

    for (triple in triples) {
        if (triple.size != 3) continue
        val validTriple = triple.toList()
        if (uniqueTriples.add(validTriple)) {
            validTriples.add(validTriple)
        }
    }

    return validTriples
}

/**
 * Decodes unicode escape sequences (e.g., `\\uXXXX`) in [content].
 */
fun safeUnicodeDecode(content: String): String {
    if (!content.contains("\\u")) return content

    val builder = StringBuilder(content.length)
    var index = 0
    while (index < content.length) {
        val char = content[index]
        if (char == '\\' && index + 5 < content.length && content[index + 1] == 'u') {
            val hex = content.substring(index + 2, index + 6)
            val codeUnit = hex.toIntOrNull(16)
            if (codeUnit != null) {
                val decoded = codeUnit.toChar()
                if (Character.isHighSurrogate(decoded) &&
                    index + 11 < content.length &&
                    content[index + 6] == '\\' &&
                    content[index + 7] == 'u'
                ) {
                    val lowHex = content.substring(index + 8, index + 12)
                    val lowUnit = lowHex.toIntOrNull(16)
                    if (lowUnit != null) {
                        val low = lowUnit.toChar()
                        if (Character.isLowSurrogate(low)) {
                            val codePoint = Character.toCodePoint(decoded, low)
                            builder.append(Character.toChars(codePoint))
                            index += 12
                            continue
                        }
                    }
                }
                builder.append(decoded)
                index += 6
                continue
            }
        }
        builder.append(char)
        index += 1
    }
    return builder.toString()
}

/**
 * Decodes unicode escape sequences (e.g., `\\uXXXX`) in [content].
 */
fun safeUnicodeDecode(content: ByteArray): String = safeUnicodeDecode(content.toString(Charsets.UTF_8))

/**
 * Closes truncated JSON at the last boundary that preserves complete values.
 */
fun fixBrokenGeneratedJson(jsonStr: String): String =
    recoverTruncatedJson(jsonStr) { candidate, _ ->
        candidate.takeIf { runCatching { Json.parseToJsonElement(it) }.isSuccess }
    } ?: jsonStr

internal fun <T : Any> recoverTruncatedJson(
    jsonStr: String,
    keepArrayEntriesIntact: Boolean = false,
    parse: (candidate: String, suffix: String) -> T?,
): T? {
    val closers = ArrayDeque<Char>()
    val boundaries = mutableListOf<Pair<Int, String>>()
    var insideString = false
    var escaped = false
    for ((index, char) in jsonStr.withIndex()) {
        if (insideString) {
            when {
                escaped -> escaped = false
                char == '\\' -> escaped = true
                char == '"' -> insideString = false
            }
            continue
        }

        when (char) {
            '"' -> {
                insideString = true
            }

            '{', '[' -> {
                closers.addFirst(if (char == '{') '}' else ']')
                boundaries.add(index + 1 to closers.joinToString(""))
            }

            '}', ']' -> {
                if (closers.removeFirstOrNull() != char) return null
            }

            ',' -> {
                // A cut inside a nested array can change the apparent number of fields in a triple.
                if (!keepArrayEntriesIntact || closers.firstOrNull() != ']' || closers.getOrNull(1) != ']') {
                    boundaries.add(index to closers.joinToString(""))
                }
            }
        }
    }
    if (closers.isEmpty()) return parse(jsonStr, "")
    if (!insideString) boundaries.add(jsonStr.length to closers.joinToString(""))

    for ((end, suffix) in boundaries.asReversed()) {
        val candidate = jsonStr.substring(0, end).trimEnd() + suffix
        parse(candidate, suffix)?.let { return it }
    }
    return null
}

/**
 * Executes [block] with exponential backoff and jitter.
 */
@Suppress("TooGenericExceptionCaught")
fun <T> retryWithBackoff(
    maxAttempts: Int,
    baseDelayMillis: Long = 250,
    maxDelayMillis: Long = 4000,
    jitterMillis: Long = 100,
    retryOn: (Exception) -> Boolean = { true },
    block: () -> T,
): T {
    require(maxAttempts >= 1) { "maxAttempts must be >= 1" }
    var attempt = 0
    while (attempt < maxAttempts) {
        try {
            return block()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Error) {
            throw e
        } catch (e: Exception) {
            if (!retryOn(e) || attempt == maxAttempts - 1) {
                throw e
            }
        }
        val exponent = 1 shl attempt.coerceAtMost(10)
        val delay = min(maxDelayMillis, baseDelayMillis * exponent.toLong())
        val jitter = if (jitterMillis > 0) Random.nextLong(0, jitterMillis) else 0
        Thread.sleep(delay + jitter)
        attempt += 1
    }
    error("retryWithBackoff: unreachable")
}

/**
 * Executes [block] with exponential backoff and jitter without blocking the thread.
 */
@Suppress("TooGenericExceptionCaught")
suspend fun <T> retryWithBackoffSuspend(
    maxAttempts: Int,
    baseDelayMillis: Long = 250,
    maxDelayMillis: Long = 4000,
    jitterMillis: Long = 100,
    retryOn: (Exception) -> Boolean = { true },
    block: suspend () -> T,
): T {
    require(maxAttempts >= 1) { "maxAttempts must be >= 1" }
    var attempt = 0
    while (attempt < maxAttempts) {
        try {
            return block()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Error) {
            throw e
        } catch (e: Exception) {
            if (!retryOn(e) || attempt == maxAttempts - 1) {
                throw e
            }
        }
        val exponent = 1 shl attempt.coerceAtMost(10)
        val delayMillis = min(maxDelayMillis, baseDelayMillis * exponent.toLong())
        val jitter = if (jitterMillis > 0) Random.nextLong(0, jitterMillis) else 0
        delay(delayMillis + jitter)
        attempt += 1
    }
    error("retryWithBackoffSuspend: unreachable")
}

/**
 * Converts `{placeholder}` style strings to `${placeholder}` templates.
 */
fun convertFormatToTemplate(
    originalString: String,
    placeholderMapping: Map<String, String>? = null,
    staticValues: Map<String, Any>? = null,
): String {
    val mapping = placeholderMapping ?: emptyMap()
    val statics = staticValues ?: emptyMap()
    return TEMPLATE_PLACEHOLDER_REGEX.replace(originalString) { matchResult ->
        val originalPlaceholder = matchResult.groupValues[1]
        when {
            statics.containsKey(originalPlaceholder) -> statics.getValue(originalPlaceholder).toString()
            else -> "\${${mapping[originalPlaceholder] ?: originalPlaceholder}}"
        }
    }
}

private val TEMPLATE_PLACEHOLDER_REGEX = Regex("\\{(\\w+)\\}")
