package hipporag.llm

import dev.langchain4j.model.azure.AzureOpenAiChatModel
import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.ollama.OllamaChatModel
import dev.langchain4j.model.openai.OpenAiChatModel
import hipporag.config.BaseConfig
import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.File

private val logger = KotlinLogging.logger {}

internal fun usesGptCompletionLimit(modelName: String): Boolean = "gpt" in modelName

/**
 * Builds an LLM client from [globalConfig].
 */
fun getLlm(globalConfig: BaseConfig): BaseLLM {
    val provider = globalConfig.llmProvider?.lowercase()
    val modelName = globalConfig.llmName
    val gptCompletionLimit = usesGptCompletionLimit(modelName)
    val temperature = globalConfig.temperature
    val choices = globalConfig.numGenChoices
    require(choices >= 1) { "numGenChoices must be at least 1" }
    require(globalConfig.maxRetryAttempts >= 1) { "maxRetryAttempts must be at least 1" }
    val structuredFormat =
        when (globalConfig.responseFormat?.get("type")) {
            null -> null
            "text" -> ResponseFormat.TEXT
            "json_object" -> ResponseFormat.JSON
            else -> error("responseFormat.type must be text or json_object")
        }
    val backend: String
    val endpoint: String?
    val deployment: String

    val unsupportedProviders =
        setOf(
            "bedrock",
            "bedrock_llm",
            "aws_bedrock",
            "transformers",
            "transformers_llm",
            "transformers_offline",
            "transformers-offline",
            "vllm",
            "vllm_offline",
            "vllm-offline",
        )

    if (provider in unsupportedProviders) {
        error(
            "LLM provider '$provider' is not supported in the Kotlin port yet. " +
                "Supported providers: OpenAI-compatible (default), Azure (set azureEndpoint), " +
                "and Ollama (set llmProvider=ollama or use an Ollama base URL).",
        )
    } else if (provider != null && provider !in setOf("openai", "azure", "ollama")) {
        logger.warn { "Unknown LLM provider '$provider'. Falling back to OpenAI-compatible settings." }
    }

    val delegate =
        when {
            globalConfig.azureEndpoint != null -> {
                val apiKey =
                    globalConfig.azureApiKey ?: System.getenv("AZURE_OPENAI_API_KEY")
                        ?: error("Azure OpenAI API key not configured. Set azureApiKey in config or AZURE_OPENAI_API_KEY env var.")
                backend = "azure"
                endpoint = globalConfig.azureEndpoint
                deployment = globalConfig.azureDeploymentName ?: modelName
                if (choices > 1 || gptCompletionLimit) {
                    AzureMultiChoiceLLM(globalConfig, checkNotNull(endpoint), deployment, apiKey, structuredFormat)
                } else {
                    val model =
                        AzureOpenAiChatModel
                            .builder()
                            .apiKey(apiKey)
                            .endpoint(endpoint)
                            .deploymentName(deployment)
                            .temperature(temperature)
                            .seed(globalConfig.seed?.toLong())
                            .maxTokens(globalConfig.maxNewTokens)
                            .maxRetries(0)
                            .build()
                    LangChainChatLLM(model, structuredFormat)
                }
            }

            provider == "ollama" || (globalConfig.llmBaseUrl?.contains("ollama") == true) -> {
                require(choices == 1) { "Ollama chat supports numGenChoices=1" }
                backend = "ollama"
                endpoint = globalConfig.ollamaBaseUrl ?: globalConfig.llmBaseUrl ?: "http://localhost:11434"
                deployment = globalConfig.ollamaModelName ?: modelName
                val model =
                    OllamaChatModel
                        .builder()
                        .baseUrl(endpoint)
                        .modelName(deployment)
                        .temperature(temperature)
                        .seed(globalConfig.seed)
                        .numPredict(globalConfig.maxNewTokens)
                        .maxRetries(0)
                        .build()
                LangChainChatLLM(model, structuredFormat)
            }

            else -> {
                backend = "openai"
                endpoint = globalConfig.llmBaseUrl
                deployment = modelName
                val apiKey =
                    globalConfig.openAiApiKey ?: System.getenv("OPENAI_API_KEY")
                        ?: error("OpenAI API key not configured. Set openAiApiKey in config or OPENAI_API_KEY env var.")
                if (choices > 1) {
                    OpenAiMultiChoiceLLM(globalConfig, apiKey, structuredFormat)
                } else {
                    val model =
                        OpenAiChatModel
                            .builder()
                            .apiKey(apiKey)
                            .modelName(modelName)
                            .temperature(temperature)
                            .seed(globalConfig.seed)
                            .maxRetries(0)
                            .apply {
                                endpoint?.let { baseUrl(it) }
                                val limit = globalConfig.maxNewTokens
                                if (gptCompletionLimit) maxCompletionTokens(limit) else maxTokens(limit)
                            }.build()
                    LangChainChatLLM(model, structuredFormat, gptCompletionLimit)
                }
            }
        }

    return CachedLLM(
        delegate = delegate,
        cacheFile = File(globalConfig.saveDir, "llm_cache/responses.sqlite"),
        requestSettings =
            mapOf(
                "provider" to backend,
                "endpoint" to endpoint.orEmpty(),
                "model" to deployment,
                "temperature" to temperature.toString(),
                "seed" to globalConfig.seed.toString(),
                "maxTokens" to globalConfig.maxNewTokens.toString(),
                "choices" to choices.toString(),
                "structuredFormat" to globalConfig.responseFormat?.get("type").orEmpty(),
            ) + if (gptCompletionLimit && backend != "ollama") mapOf("tokenLimitField" to "max_completion_tokens") else emptyMap(),
        maxAttempts = globalConfig.maxRetryAttempts,
    )
}
