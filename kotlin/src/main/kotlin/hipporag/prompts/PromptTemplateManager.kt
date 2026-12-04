@file:OptIn(ExperimentalSerializationApi::class)

package hipporag.prompts

import hipporag.utils.Message
import hipporag.utils.jsonWithDefaults
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonClassDiscriminator
import java.io.File
import java.io.IOException
import java.net.JarURLConnection
import java.net.URL
import kotlin.OptIn

/**
 * Loads and renders prompt templates with simple variable substitution.
 */
class PromptTemplateManager(
    private val roleMapping: Map<String, String>,
) {
    private val templates: Map<String, PromptTemplate> = PromptTemplates.templates

    /**
     * Renders a template named [name] with a single `prompt_user` variable.
     */
    fun render(
        name: String,
        promptUser: String,
    ): List<Message> = render(name, mapOf("prompt_user" to promptUser))

    /**
     * Renders a template named [name] with arbitrary [variables].
     */
    fun render(
        name: String,
        variables: Map<String, String>,
    ): List<Message> {
        val template = templates[name] ?: throw IllegalArgumentException("Template '$name' not found.")
        return when (template) {
            is PromptTemplate.Text -> {
                listOf(
                    Message(role = roleMapping["user"] ?: "user", content = substitutePrompt(template.template, variables)),
                )
            }

            is PromptTemplate.Chat -> {
                template.messages.map { msg ->
                    val role = roleMapping[msg.role] ?: msg.role
                    Message(role = role, content = substitutePrompt(msg.content, variables))
                }
            }
        }
    }

    /** Returns all available template names. */
    fun listTemplateNames(): List<String> = templates.keys.toList()

    /** Returns true if [name] exists in the template catalog. */
    fun isTemplateNameValid(name: String): Boolean = templates.containsKey(name)
}

private val promptPlaceholder = Regex("""\$(\$|[a-zA-Z_][a-zA-Z_0-9]*|\{[a-zA-Z_][a-zA-Z_0-9]*\})?""")

internal fun substitutePrompt(
    template: String,
    variables: Map<String, String>,
): String =
    promptPlaceholder.replace(template) { match ->
        val placeholder = match.groups[1]?.value
        require(placeholder != null) { "Invalid prompt placeholder at offset ${match.range.first}" }
        if (placeholder == "$") {
            "$"
        } else {
            val key = placeholder.removeSurrounding("{", "}")
            requireNotNull(variables[key]) { "Missing prompt variable '$key'." }
        }
    }

/**
 * Sealed prompt template representation loaded from JSON resources.
 */
@Serializable
@JsonClassDiscriminator("type")
sealed class PromptTemplate {
    /**
     * Plain text template.
     *
     * @property template template string with placeholders.
     */
    @Serializable
    @SerialName("text")
    data class Text(
        val template: String,
    ) : PromptTemplate()

    /**
     * Multi-message chat template.
     *
     * @property messages ordered message templates.
     */
    @Serializable
    @SerialName("chat")
    data class Chat(
        val messages: List<PromptMessageTemplate>,
    ) : PromptTemplate()
}

/**
 * Template entry for an individual chat message.
 *
 * @property role message role (e.g., system/user/assistant).
 * @property content message content with variable placeholders.
 */
@Serializable
data class PromptMessageTemplate(
    val role: String,
    val content: String,
)

/**
 * Lazily-loaded prompt template catalog.
 */
object PromptTemplates {
    private val logger = KotlinLogging.logger {}

    /** Loaded templates keyed by name. */
    val templates: Map<String, PromptTemplate> by lazy {
        loadTemplates()
    }

    private val json = jsonWithDefaults { ignoreUnknownKeys = true }

    internal fun loadTemplates(classLoader: ClassLoader = javaClass.classLoader): Map<String, PromptTemplate> {
        val templatesPath = "prompts/templates"
        val templatesUrl =
            checkNotNull(classLoader.getResource(templatesPath)) {
                "Templates directory '$templatesPath' not found in resources."
            }
        val templateFiles = listTemplateFiles(templatesUrl, templatesPath)
        check(templateFiles.isNotEmpty()) { "No template files found under '$templatesPath'." }
        return templateFiles.associate { fileName ->
            val resourcePath = "$templatesPath/$fileName"
            val template =
                try {
                    val content =
                        checkNotNull(classLoader.getResourceAsStream(resourcePath)) {
                            "Template resource '$resourcePath' not found."
                        }.bufferedReader().use { it.readText() }
                    json.decodeFromString<PromptTemplate>(content)
                } catch (e: IOException) {
                    throw IllegalStateException("Cannot read prompt template '$resourcePath'.", e)
                } catch (e: SerializationException) {
                    throw IllegalArgumentException("Invalid prompt template '$resourcePath'.", e)
                }
            fileName.substringBeforeLast(".json") to template
        }
    }

    private fun listTemplateFiles(
        templatesUrl: URL,
        templatesPath: String,
    ): List<String> =
        when (templatesUrl.protocol) {
            "file" -> {
                val dir = File(templatesUrl.toURI())
                if (!dir.isDirectory) {
                    emptyList()
                } else {
                    dir
                        .listFiles { _, name -> name.endsWith(".json") }
                        ?.map { it.name }
                        ?: emptyList()
                }
            }

            "jar" -> {
                listTemplateFilesFromJar(templatesUrl, templatesPath)
            }

            else -> {
                logger.warn { "Unsupported templates URL protocol '${templatesUrl.protocol}'." }
                emptyList()
            }
        }

    private fun listTemplateFilesFromJar(
        templatesUrl: URL,
        templatesPath: String,
    ): List<String> {
        val connection = templatesUrl.openConnection() as? JarURLConnection
        val jarFile = connection?.jarFile ?: return emptyList()
        val entryPrefix =
            connection.entryName?.let { if (it.endsWith("/")) it else "$it/" }
                ?: "$templatesPath/"

        return jarFile
            .entries()
            .asSequence()
            .filter { !it.isDirectory && it.name.startsWith(entryPrefix) && it.name.endsWith(".json") }
            .map { it.name.removePrefix(entryPrefix) }
            .toList()
    }
}
