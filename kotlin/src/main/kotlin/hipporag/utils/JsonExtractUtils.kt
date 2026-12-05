package hipporag.utils

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

/**
 * Extracts a JSON object from [response] that contains the given [key].
 */
fun extractJsonObjectWithKey(
    response: String,
    key: String,
    json: Json,
): JsonObject? {
    val escapedKey = Regex.escape(key)
    val pattern =
        Regex(
            "\\{[^{}]*\"$escapedKey\"\\s*:\\s*\\[[\\s\\S]*?\\][^{}]*\\}",
            RegexOption.DOT_MATCHES_ALL,
        )
    val match = pattern.find(response) ?: return null
    return runCatching { json.parseToJsonElement(match.value).jsonObject }.getOrNull()
}

/** Parses a structured extraction result and recovers complete values when generation reached its token limit. */
internal fun extractResponseArray(
    result: LlmResult,
    key: String,
    json: Json,
): JsonArray? {
    fun parse(text: String): JsonArray? {
        val direct = runCatching { json.parseToJsonElement(text) }.getOrNull()
        return when {
            direct is JsonObject -> direct[key] as? JsonArray
            direct is JsonArray && key == "named_entities" -> direct
            else -> extractJsonObjectWithKey(text, key, json)?.get(key) as? JsonArray
        }
    }

    fun completeValues(values: JsonArray): List<JsonElement> =
        when (key) {
            "named_entities" -> values.filter(::isNonBlankJsonString)
            "triples" -> values.filter { it is JsonArray && it.size == 3 && it.all(::isNonBlankJsonString) }
            else -> values
        }

    val body =
        result.response
            .trim()
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()
    parse(body)?.let { values ->
        val complete = completeValues(values)
        return if (values.isEmpty() || complete.isNotEmpty()) JsonArray(complete) else null
    }
    if (result.metadata["finish_reason"] != "length") return null

    val start = body.indexOfFirst { it == '{' || it == '[' }
    if (start < 0) return null
    return recoverTruncatedJson(body.substring(start), keepArrayEntriesIntact = key == "triples") { candidate, suffix ->
        val values = parse(candidate) ?: return@recoverTruncatedJson null
        val complete = completeValues(values)
        if (complete.isNotEmpty() || (values.isEmpty() && ']' !in suffix)) JsonArray(complete) else null
    }
}

private fun isNonBlankJsonString(value: JsonElement): Boolean = value is JsonPrimitive && value.isString && value.content.isNotBlank()
