package hipporag.llm

import com.azure.ai.openai.OpenAIClient
import com.azure.ai.openai.OpenAIClientBuilder
import com.azure.ai.openai.models.ChatCompletions
import com.azure.ai.openai.models.ChatCompletionsOptions
import com.azure.json.JsonProviders
import com.sun.net.httpserver.HttpServer
import hipporag.HippoRag
import hipporag.config.BaseConfig
import hipporag.informationextraction.OpenIE
import hipporag.utils.EmbeddingRow
import hipporag.utils.LlmResult
import hipporag.utils.Message
import hipporag.utils.applyConfigOverrides
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkConstructor
import io.mockk.mockkStatic
import io.mockk.slot
import io.mockk.unmockkConstructor
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LlmRecoveryTest {
    @Test
    fun openAiRequestUsesGenerationSettingsRetriesAndPersistsResponse() {
        val temp = createTempDirectory().toFile()
        val requests = CopyOnWriteArrayList<String>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/chat/completions") { exchange ->
            val requestBody = exchange.requestBody.bufferedReader().use { it.readText() }
            requests.add(requestBody)
            val request = Json.parseToJsonElement(requestBody).jsonObject
            val choices = request["n"]?.jsonPrimitive?.int ?: 1
            val status = if (requests.size == 1) 429 else 200
            val response =
                if (status == 429) {
                    """{"error":{"message":"rate limited"}}"""
                } else {
                    val first =
                        """
                        {"index":0,"message":{"role":"assistant","content":"{\"named_entities\":[\"Ada\"]"},"finish_reason":"length"}
                        """.trimIndent()
                    val second = """{"index":1,"message":{"role":"assistant","content":"second choice"},"finish_reason":"stop"}"""
                    val returned = if (choices > 1) "$first,$second" else first
                    """
                    {"id":"chat-test","model":"test-model","choices":[$returned],
                     "usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}
                    """.trimIndent()
                }
            val bytes = response.toByteArray()
            exchange.responseHeaders.set("Content-Type", "application/json")
            exchange.sendResponseHeaders(status, bytes.size.toLong())
            exchange.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val config =
                applyConfigOverrides(
                    BaseConfig(
                        saveDir = temp.path,
                        llmName = "test-model",
                        llmBaseUrl = "http://127.0.0.1:${server.address.port}/v1",
                        openAiApiKey = "test-key",
                    ),
                    Json
                        .parseToJsonElement(
                            """{"seed":17,"num_gen_choices":2,"max_retry_attempts":2,"max_new_tokens":32,"response_format":{"type":"json_object"}}""",
                        ).jsonObject,
                )
            val messages = listOf(Message("user", "Return entities as JSON"))
            val result = getLlm(config).inferStructured(messages, "named_entities")
            assertFalse(result.cacheHit)
            assertEquals("length", result.metadata["finish_reason"])
            assertEquals(11, result.metadata["prompt_tokens"])
            assertEquals("""{"named_entities":["Ada"]""", result.response)

            val cached = getLlm(config).inferStructured(messages, "named_entities")
            assertTrue(cached.cacheHit)
            assertEquals(result.copy(cacheHit = true), cached)
            assertEquals(2, requests.size)

            val request = Json.parseToJsonElement(requests.last()).jsonObject
            assertEquals(17, request.getValue("seed").jsonPrimitive.int)
            assertEquals(2, request.getValue("n").jsonPrimitive.int)
            assertEquals(32, request.getValue("max_tokens").jsonPrimitive.int)
            val format = request.getValue("response_format").jsonObject
            assertEquals("json_object", format.getValue("type").jsonPrimitive.content)

            val plain = getLlm(config).infer(messages)
            assertFalse(plain.cacheHit)
            assertNull(Json.parseToJsonElement(requests.last()).jsonObject["response_format"])

            assertFalse(getLlm(config.copy(numGenChoices = 1)).inferStructured(messages, "named_entities").cacheHit)
            val singleChoiceRequest = Json.parseToJsonElement(requests.last()).jsonObject
            assertEquals(format, singleChoiceRequest["response_format"])

            val noFormat = applyConfigOverrides(config.copy(), Json.parseToJsonElement("""{"response_format":null}""").jsonObject)
            assertFalse(getLlm(noFormat).inferStructured(messages, "named_entities").cacheHit)
            assertNull(Json.parseToJsonElement(requests.last()).jsonObject["response_format"])
        } finally {
            server.stop(0)
            temp.deleteRecursively()
        }
    }

    @Test
    fun azureUsesConfiguredChoicesAndReturnsTheFirst() {
        val temp = createTempDirectory().toFile()
        val client = mockk<OpenAIClient>()
        val options = slot<ChatCompletionsOptions>()
        val body =
            """
            {"id":"azure-test","created":1,"model":"test-model","choices":[
              {"index":0,"message":{"role":"assistant","content":"{\"named_entities\":[\"Ada\"]}"},"finish_reason":"stop"},
              {"index":1,"message":{"role":"assistant","content":"second choice"},"finish_reason":"length"}
            ],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}
            """.trimIndent()
        every { client.getChatCompletions("test-deployment", capture(options)) } returns
            JsonProviders.createReader(body).use { ChatCompletions.fromJson(it) }

        mockkConstructor(OpenAIClientBuilder::class)
        try {
            every { anyConstructed<OpenAIClientBuilder>().buildClient() } returns client
            val config =
                BaseConfig(
                    saveDir = temp.path,
                    azureEndpoint = "https://test.invalid",
                    azureApiKey = "test-key",
                    azureDeploymentName = "test-deployment",
                    numGenChoices = 2,
                    maxNewTokens = 32,
                    seed = 17,
                )
            val result = getLlm(config).inferStructured(listOf(Message("user", "JSON entities")), "named_entities")

            assertEquals("""{"named_entities":["Ada"]}""", result.response)
            assertEquals("stop", result.metadata["finish_reason"])
            assertEquals(2, options.captured.n)
            assertEquals(17L, options.captured.seed)
            assertEquals(32, options.captured.maxTokens)
            assertEquals("json_object", options.captured.responseFormat.type)
        } finally {
            unmockkConstructor(OpenAIClientBuilder::class)
            temp.deleteRecursively()
        }
    }

    @Test
    fun onlineOpenieOverlapsRequestsAndKeepsCompleteTruncatedValues() {
        val concurrentNer = CountDownLatch(2)
        val model =
            object : BaseLLM {
                override fun infer(messages: List<Message>): LlmResult = error("Structured inference expected")

                override fun inferStructured(
                    messages: List<Message>,
                    arrayField: String,
                ): LlmResult {
                    if (arrayField == "named_entities") {
                        concurrentNer.countDown()
                        check(concurrentNer.await(5, TimeUnit.SECONDS)) { "NER requests ran sequentially" }
                        return LlmResult(
                            """```json
                              |{"named_entities":["Ada","London","incomplete
                            """.trimMargin(),
                            mapOf("finish_reason" to "length"),
                        )
                    }
                    assertTrue(messages.last().content.contains("London"))
                    return LlmResult(
                        """{"triples":[["Ada","visited","London"],["Ada","left","incomplete""",
                        mapOf("finish_reason" to "length"),
                        cacheHit = true,
                    )
                }
            }
        val rows = listOf("first", "second").associateWith { EmbeddingRow(it, "Ada visited London") }
        val (entities, triples) = OpenIE(model).batchOpenie(rows)

        assertEquals(rows.keys, triples.keys)
        for (id in rows.keys) {
            assertEquals(listOf("Ada", "London"), entities.getValue(id).uniqueEntities)
            assertEquals(listOf(listOf("Ada", "visited", "London")), triples.getValue(id).triples)
            assertEquals(true, triples.getValue(id).metadata["cache_hit"])
        }
    }

    @Test
    fun failedExtractionIsRetriedWithoutRedoingSuccessfulPassages() {
        val temp = createTempDirectory().toFile()
        val processed = mutableListOf<String>()
        val model =
            object : BaseLLM {
                override fun infer(messages: List<Message>): LlmResult = error("Structured inference expected")

                override fun inferStructured(
                    messages: List<Message>,
                    arrayField: String,
                ): LlmResult {
                    val passage = if (messages.last().content.contains("retry later")) "retry later" else "saved once"
                    if (arrayField == "named_entities") return LlmResult("""{"named_entities":[]}""", emptyMap())
                    processed.add(passage)
                    val failed = passage == "retry later" && processed.count { it == passage } == 1
                    val response = if (failed) "invalid" else """{"triples":[]}"""
                    return LlmResult(response, emptyMap())
                }
            }
        try {
            mockkStatic(::getLlm) {
                every { getLlm(any()) } returns model
                val config = BaseConfig(saveDir = temp.path, openieMode = "offline")
                val docs = listOf("saved once", "retry later")
                assertFailsWith<IllegalStateException> { HippoRag(config).preOpenie(docs) }
                assertTrue(File(temp, "openie_results_ner_${config.llmName}.json").isFile)
                HippoRag(config).preOpenie(docs)
                assertEquals(listOf("saved once", "retry later", "retry later"), processed)
            }
        } finally {
            temp.deleteRecursively()
        }
    }
}
