package hipporag.llm

import com.azure.ai.openai.OpenAIClient
import com.azure.ai.openai.OpenAIClientBuilder
import com.azure.ai.openai.models.ChatCompletions
import com.azure.ai.openai.models.ChatCompletionsOptions
import com.azure.json.JsonProviders
import com.sun.net.httpserver.HttpServer
import dev.langchain4j.exception.AuthenticationException
import dev.langchain4j.exception.HttpException
import hipporag.HippoRag
import hipporag.config.BaseConfig
import hipporag.informationextraction.OpenIE
import hipporag.utils.EmbeddingRow
import hipporag.utils.LlmResult
import hipporag.utils.Message
import hipporag.utils.OpenieResults
import hipporag.utils.applyConfigOverrides
import hipporag.utils.computeMdHashId
import hipporag.utils.extractResponseArray
import hipporag.utils.jsonWithDefaults
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkConstructor
import io.mockk.mockkStatic
import io.mockk.slot
import io.mockk.unmockkConstructor
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.net.InetSocketAddress
import java.security.MessageDigest
import java.sql.DriverManager
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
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

            for (choices in listOf(1, 2)) {
                val limitedConfig = config.copy(numGenChoices = choices)
                val limited = getLlm(limitedConfig).infer(messages, maxOutputTokens = 512)
                assertFalse(limited.cacheHit)
                val limitedRequest = Json.parseToJsonElement(requests.last()).jsonObject
                assertEquals(512, limitedRequest.getValue("max_tokens").jsonPrimitive.int)
                val requestCount = requests.size
                assertTrue(getLlm(limitedConfig).infer(messages, maxOutputTokens = 512).cacheHit)
                assertEquals(requestCount, requests.size)
            }

            for (choices in listOf(1, 2)) {
                val gpt = getLlm(config.copy(llmName = "gpt-4o-mini", numGenChoices = choices))
                gpt.inferStructured(messages, "named_entities")
                val structuredRequest = Json.parseToJsonElement(requests.last()).jsonObject
                assertEquals(32, structuredRequest.getValue("max_completion_tokens").jsonPrimitive.int)
                assertEquals(format, structuredRequest["response_format"])
                assertNull(structuredRequest["max_tokens"])

                gpt.infer(messages, maxOutputTokens = 512)
                val limitedRequest = Json.parseToJsonElement(requests.last()).jsonObject
                assertEquals(512, limitedRequest.getValue("max_completion_tokens").jsonPrimitive.int)
                assertNull(limitedRequest["max_tokens"])
                assertNull(limitedRequest["response_format"])
            }
            getLlm(config.copy(llmName = "gpt-4o-mini", maxNewTokens = null)).infer(messages)
            val unlimitedRequest = Json.parseToJsonElement(requests.last()).jsonObject
            assertNull(unlimitedRequest["max_completion_tokens"])
            assertNull(unlimitedRequest["max_tokens"])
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
                    llmName = "test-model",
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

            getLlm(config).infer(listOf(Message("user", "Rerank these facts")), maxOutputTokens = 512)
            assertEquals(512, options.captured.maxTokens)
            assertNull(options.captured.responseFormat)

            for (choices in listOf(1, 2)) {
                val gpt = getLlm(config.copy(llmName = "gpt-4o-mini", numGenChoices = choices))
                gpt.inferStructured(listOf(Message("user", "JSON entities")), "named_entities")
                assertEquals(32, options.captured.maxCompletionTokens)
                assertNull(options.captured.maxTokens)
                assertEquals("json_object", options.captured.responseFormat.type)

                gpt.infer(listOf(Message("user", "Rerank these facts")), maxOutputTokens = 512)
                assertEquals(512, options.captured.maxCompletionTokens)
                assertNull(options.captured.maxTokens)
            }
        } finally {
            unmockkConstructor(OpenAIClientBuilder::class)
            temp.deleteRecursively()
        }
    }

    @Test
    fun cacheRecoversAfterInitializationFailureAndRepairsUnreadableRows() {
        val temp = createTempDirectory().toFile()
        try {
            val file = File(temp, "responses.sqlite")
            assertTrue(file.mkdir())
            var calls = 0
            val delegate =
                object : BaseLLM {
                    override fun infer(messages: List<Message>): LlmResult = LlmResult("response ${++calls}", emptyMap())
                }
            val llm = CachedLLM(delegate, file, emptyMap(), maxAttempts = 1)
            val messages = listOf(Message("user", "request"))
            assertEquals("response 1", llm.infer(messages).response)
            assertTrue(file.delete())
            Thread.sleep(1100)
            assertEquals("response 2", llm.infer(messages).response)
            assertTrue(llm.infer(messages).cacheHit)

            DriverManager.getConnection("jdbc:sqlite:${file.path}").use { connection ->
                connection.createStatement().use { it.executeUpdate("UPDATE kotlin_responses SET result = 'unreadable'") }
            }
            assertEquals("response 3", llm.infer(messages).response)
            assertEquals(LlmResult("response 3", emptyMap(), cacheHit = true), llm.infer(messages))
            assertEquals(3, calls)
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test
    fun unrelatedCacheHitDoesNotWaitForProviderRequest() {
        val temp = createTempDirectory().toFile()
        val enteredProvider = CountDownLatch(1)
        val releaseProvider = CountDownLatch(1)
        val executor = Executors.newFixedThreadPool(2)
        try {
            val requests = (0..64).map { listOf(Message("user", "request $it")) }
            val serializer = ListSerializer(Message.serializer())
            val json = jsonWithDefaults()
            val (cached, blocked) =
                requests
                    .groupBy { messages ->
                        val inputs = "{}\n\n${json.encodeToString(serializer, messages)}"
                        val digest = MessageDigest.getInstance("SHA-256").digest(inputs.toByteArray())
                        digest[0].toInt() and 63
                    }.values
                    .first { it.size > 1 }
            val delegate =
                object : BaseLLM {
                    override fun infer(messages: List<Message>): LlmResult {
                        if (messages == blocked) {
                            enteredProvider.countDown()
                            check(releaseProvider.await(10, TimeUnit.SECONDS))
                        }
                        return LlmResult(messages.single().content, emptyMap())
                    }
                }
            val llm = CachedLLM(delegate, File(temp, "responses.sqlite"), emptyMap(), maxAttempts = 1)
            llm.infer(cached)
            val pending = executor.submit<LlmResult> { llm.infer(blocked) }
            assertTrue(enteredProvider.await(5, TimeUnit.SECONDS))
            val hit = executor.submit<LlmResult> { llm.infer(cached) }
            assertTrue(hit.get(5, TimeUnit.SECONDS).cacheHit)
            releaseProvider.countDown()
            assertEquals(blocked.single().content, pending.get(5, TimeUnit.SECONDS).response)
        } finally {
            releaseProvider.countDown()
            executor.shutdownNow()
            executor.awaitTermination(5, TimeUnit.SECONDS)
            temp.deleteRecursively()
        }
    }

    @Test
    fun mappedAuthenticationFailureIsNotRetriedAndDoesNotPoisonTheRequestKey() {
        val temp = createTempDirectory().toFile()
        try {
            var calls = 0
            val delegate =
                object : BaseLLM {
                    override fun infer(messages: List<Message>): LlmResult {
                        if (++calls == 1) throw AuthenticationException(HttpException(401, "invalid credentials"))
                        return LlmResult("recovered", emptyMap())
                    }
                }
            val llm = CachedLLM(delegate, File(temp, "responses.sqlite"), emptyMap(), maxAttempts = 5)
            val messages = listOf(Message("user", "request"))
            assertFailsWith<AuthenticationException> { llm.infer(messages) }
            assertEquals(1, calls)
            assertEquals("recovered", llm.infer(messages).response)
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test
    fun truncatedTriplesPreserveOnlyCompleteEntries() {
        fun recover(response: String): String? =
            extractResponseArray(LlmResult(response, mapOf("finish_reason" to "length")), "triples", Json)?.toString()

        assertEquals("[]", recover("""{"triples":[]"""))
        assertNull(recover("""{"triples":["""))
        assertNull(recover("""{"triples":[["Ada","left","London","extra"""))
        assertNull(recover("""{"triples":[["Ada","left","London","""))
        assertEquals("""[["Ada","left","London"]]""", recover("""{"triples":[["Ada","left","London""""))
        assertEquals(
            """[["Grace","visited","Paris"]]""",
            recover("""{"triples":[["Grace","visited","Paris"],["Ada","left","London","extra"""),
        )
    }

    @Test
    fun onlineOpenieOverlapsRequestsAndKeepsCompleteTruncatedValues() {
        val concurrentNer = CountDownLatch(2)
        val namedEntities = mapOf("first passage" to "Ada", "second passage" to "Grace")
        val model =
            object : BaseLLM {
                override fun infer(messages: List<Message>): LlmResult = error("Structured inference expected")

                override fun inferStructured(
                    messages: List<Message>,
                    arrayField: String,
                ): LlmResult {
                    val prompt = messages.last().content
                    val (passage, entity) = namedEntities.entries.single { (passage, _) -> passage in prompt }
                    if (arrayField == "named_entities") {
                        concurrentNer.countDown()
                        check(concurrentNer.await(5, TimeUnit.SECONDS)) { "NER requests ran sequentially" }
                        return LlmResult(
                            """```json
                              |{"named_entities":["$entity","incomplete
                            """.trimMargin(),
                            mapOf("finish_reason" to "length"),
                        )
                    }
                    assertTrue(entity in prompt)
                    assertFalse(namedEntities.filterKeys { it != passage }.values.single() in prompt)
                    return LlmResult(
                        """{"triples":[["$entity","visited","London"],["$entity","left","incomplete""",
                        mapOf("finish_reason" to "length"),
                        cacheHit = true,
                    )
                }
            }
        val rows = namedEntities.keys.associateWith { EmbeddingRow(it, it) }
        val (entities, triples) = OpenIE(model).batchOpenie(rows)

        assertEquals(rows.keys, triples.keys)
        for (id in rows.keys) {
            val entity = namedEntities.getValue(id)
            assertEquals(listOf(entity), entities.getValue(id).uniqueEntities)
            assertEquals(listOf(listOf(entity, "visited", "London")), triples.getValue(id).triples)
            assertEquals(true, triples.getValue(id).metadata["cache_hit"])
        }
    }

    @Test
    fun openieCacheReusesPassagesWithMissingOrStaleIds() {
        val temp = createTempDirectory().toFile()
        try {
            val config = BaseConfig(saveDir = temp.path, openieMode = "offline", llmProvider = "bedrock")
            val cache = File(temp, "openie_results_ner_${config.llmName}.json")
            cache.writeText(
                """
                {"docs":[
                  {"passage":"Ada visited London","extracted_entities":["Ada"],"extracted_triples":[["Ada","visited","London"]]},
                  {"idx":"stale-id","passage":"Grace visited Paris","extracted_entities":["Grace"],"extracted_triples":[]}
                ],"avg_ent_chars":4,"avg_ent_words":1}
                """.trimIndent(),
            )
            val passages = listOf("Ada visited London", "Grace visited Paris")
            HippoRag(config).preOpenie(passages)

            val docs = jsonWithDefaults().decodeFromString<OpenieResults>(cache.readText()).docs
            assertEquals(passages.map { computeMdHashId(it, prefix = "chunk-") }, docs.map { it.idx })
            assertEquals(listOf(listOf("Ada", "visited", "London")), docs.first().extractedTriples)
        } finally {
            temp.deleteRecursively()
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
