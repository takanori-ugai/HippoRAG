package hipporag.llm

import com.azure.core.exception.HttpResponseException
import dev.langchain4j.exception.HttpException
import dev.langchain4j.exception.NonRetriableException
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
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutionException
import java.util.concurrent.TimeUnit

private val logger = KotlinLogging.logger {}
private val inFlightRequests = ConcurrentHashMap<Pair<File, String>, CompletableFuture<LlmResult>>()

internal class CachedLLM(
    private val delegate: BaseLLM,
    cacheFile: File,
    requestSettings: Map<String, String>,
    private val maxAttempts: Int,
) : BaseLLM {
    private val json = jsonWithDefaults()
    private val settingsKey = json.encodeToString(MapSerializer(String.serializer(), String.serializer()), requestSettings.toSortedMap())
    private val messagesSerializer = ListSerializer(Message.serializer())
    private val cachePath = cacheFile.canonicalFile
    private val initializationLock = Any()

    @Volatile
    private var cacheReady = false

    @Volatile
    private var initializationFailedAt: Long? = null

    private fun initializeCache(): Boolean {
        if (cacheReady || initializationCoolingDown()) return cacheReady
        return synchronized(initializationLock) {
            if (cacheReady || initializationCoolingDown()) return@synchronized cacheReady
            cacheReady =
                cacheAccess {
                    cachePath.parentFile?.mkdirs()
                    connect().use { connection ->
                        connection.createStatement().use {
                            it.execute("CREATE TABLE IF NOT EXISTS kotlin_responses (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
                        }
                    }
                    true
                } ?: false
            if (!cacheReady) initializationFailedAt = System.nanoTime()
            cacheReady
        }
    }

    private fun initializationCoolingDown(): Boolean =
        initializationFailedAt?.let { System.nanoTime() - it < TimeUnit.SECONDS.toNanos(1) } ?: false

    override fun infer(messages: List<Message>): LlmResult = inferCached(messages, arrayField = null)

    override fun infer(
        messages: List<Message>,
        maxOutputTokens: Int,
    ): LlmResult = inferCached(messages, arrayField = null, maxOutputTokens = maxOutputTokens)

    override fun inferStructured(
        messages: List<Message>,
        arrayField: String,
    ): LlmResult = inferCached(messages, arrayField)

    private fun inferCached(
        messages: List<Message>,
        arrayField: String?,
        maxOutputTokens: Int? = null,
    ): LlmResult {
        val inputs =
            buildList {
                add(settingsKey)
                add(arrayField.orEmpty())
                if (maxOutputTokens != null) add(maxOutputTokens.toString())
                add(json.encodeToString(messagesSerializer, messages))
            }
        val digest = MessageDigest.getInstance("SHA-256").digest(inputs.joinToString("\n").toByteArray())
        val key = HexFormat.of().formatHex(digest)
        val requestKey = cachePath to key
        val request = CompletableFuture<LlmResult>()
        val pending = inFlightRequests.putIfAbsent(requestKey, request)
        if (pending != null) {
            return try {
                pending.get()
            } catch (e: ExecutionException) {
                throw e.cause ?: e
            }
        }

        return try {
            runCatching {
                val cached = if (initializeCache()) read(key) else null
                if (cached != null && isValidResponse(cached, arrayField)) {
                    cached.copy(cacheHit = true)
                } else {
                    fetchAndCache(key, messages, arrayField, maxOutputTokens)
                }
            }.onSuccess(request::complete)
                .onFailure(request::completeExceptionally)
                .getOrThrow()
        } finally {
            inFlightRequests.remove(requestKey, request)
        }
    }

    private fun fetchAndCache(
        key: String,
        messages: List<Message>,
        arrayField: String?,
        maxOutputTokens: Int?,
    ): LlmResult {
        val result =
            retryWithBackoff(maxAttempts, retryOn = ::isRetryable) {
                when {
                    arrayField != null -> delegate.inferStructured(messages, arrayField)
                    maxOutputTokens != null -> delegate.infer(messages, maxOutputTokens)
                    else -> delegate.infer(messages)
                }
            }
        if (isValidResponse(result, arrayField) && initializeCache()) write(key, result)
        return result
    }

    private fun isValidResponse(
        result: LlmResult,
        arrayField: String?,
    ): Boolean = result.response.isNotBlank() && (arrayField == null || extractResponseArray(result, arrayField, json) != null)

    private fun connect(): Connection {
        val properties = Properties().apply { setProperty("busy_timeout", "5000") }
        return DriverManager.getConnection("jdbc:sqlite:${cachePath.path}", properties)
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
                val upsert =
                    """
                    INSERT INTO kotlin_responses (key, result) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET result = excluded.result
                    """.trimIndent()
                connection.prepareStatement(upsert).use { statement ->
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
        else -> (error.cause as? HttpException)?.let { isRetryableStatus(it.statusCode()) } ?: (error !is NonRetriableException)
    }

private fun isRetryableStatus(status: Int): Boolean = status == 408 || status == 409 || status == 429 || status >= 500
