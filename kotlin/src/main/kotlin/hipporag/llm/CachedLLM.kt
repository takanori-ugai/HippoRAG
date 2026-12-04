package hipporag.llm

import com.azure.core.exception.HttpResponseException
import dev.langchain4j.exception.HttpException
import hipporag.utils.LlmResult
import hipporag.utils.Message
import hipporag.utils.extractResponseArray
import hipporag.utils.jsonWithDefaults
import hipporag.utils.retryWithBackoff
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.SerializationException
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import java.io.File
import java.security.MessageDigest
import java.sql.Connection
import java.sql.DriverManager
import java.sql.SQLException
import java.util.HexFormat
import java.util.Properties

private val logger = KotlinLogging.logger {}
private val requestLocks = Array(64) { Any() }

internal class CachedLLM(
    private val delegate: BaseLLM,
    private val cacheFile: File,
    requestSettings: Map<String, String>,
    private val maxAttempts: Int,
) : BaseLLM {
    private val json = jsonWithDefaults()
    private val settingsKey = json.encodeToString(MapSerializer(String.serializer(), String.serializer()), requestSettings.toSortedMap())
    private val messagesSerializer = ListSerializer(Message.serializer())
    private val cacheReady: Boolean by lazy {
        cacheAccess {
            cacheFile.parentFile?.mkdirs()
            connect().use { connection ->
                connection.createStatement().use {
                    it.execute("CREATE TABLE IF NOT EXISTS kotlin_responses (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
                }
            }
            true
        } ?: false
    }

    override fun infer(messages: List<Message>): LlmResult = inferCached(messages, arrayField = null)

    override fun inferStructured(
        messages: List<Message>,
        arrayField: String,
    ): LlmResult = inferCached(messages, arrayField)

    private fun inferCached(
        messages: List<Message>,
        arrayField: String?,
    ): LlmResult {
        val inputs = listOf(settingsKey, arrayField.orEmpty(), json.encodeToString(messagesSerializer, messages))
        val digest = MessageDigest.getInstance("SHA-256").digest(inputs.joinToString("\n").toByteArray())
        val key = HexFormat.of().formatHex(digest)
        val lock = requestLocks[(digest[0].toInt() and 0xff) % requestLocks.size]

        return synchronized(lock) {
            if (cacheReady) read(key)?.let { return@synchronized it.copy(cacheHit = true) }
            val result =
                retryWithBackoff(maxAttempts, retryOn = ::isRetryable) {
                    if (arrayField == null) delegate.infer(messages) else delegate.inferStructured(messages, arrayField)
                }
            if (cacheReady && result.response.isNotBlank()) {
                val valid = arrayField == null || extractResponseArray(result, arrayField, json) != null
                if (valid) write(key, result)
            }
            result
        }
    }

    private fun connect(): Connection {
        val properties = Properties().apply { setProperty("busy_timeout", "5000") }
        return DriverManager.getConnection("jdbc:sqlite:${cacheFile.absolutePath}", properties)
    }

    private fun read(key: String): LlmResult? =
        cacheAccess {
            connect().use { connection ->
                connection.prepareStatement("SELECT result FROM kotlin_responses WHERE key = ?").use { statement ->
                    statement.setString(1, key)
                    statement.executeQuery().use { rows ->
                        if (rows.next()) json.decodeFromString(LlmResult.serializer(), rows.getString(1)) else null
                    }
                }
            }
        }

    private fun write(
        key: String,
        result: LlmResult,
    ) {
        cacheAccess {
            connect().use { connection ->
                connection.prepareStatement("INSERT OR IGNORE INTO kotlin_responses (key, result) VALUES (?, ?)").use { statement ->
                    statement.setString(1, key)
                    statement.setString(2, json.encodeToString(LlmResult.serializer(), result))
                    statement.executeUpdate()
                }
            }
        }
    }

    private inline fun <T> cacheAccess(block: () -> T): T? =
        try {
            block()
        } catch (e: SQLException) {
            logger.warn(e) { "LLM cache is unavailable." }
            null
        } catch (e: SerializationException) {
            logger.warn(e) { "LLM cache entry could not be serialized or read." }
            null
        }
}

private fun isRetryable(error: Exception): Boolean =
    when (error) {
        is InterruptedException, is IllegalArgumentException -> false
        is HttpException -> isRetryableStatus(error.statusCode())
        is HttpResponseException -> error.response == null || isRetryableStatus(error.response.statusCode)
        else -> true
    }

private fun isRetryableStatus(status: Int): Boolean = status == 408 || status == 409 || status == 429 || status >= 500
