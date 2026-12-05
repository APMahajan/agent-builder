
import { ChatOpenAI } from "@langchain/openai";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
  SystemMessage,
  ToolMessage,
  type BaseMessage,
} from "@langchain/core/messages";
import type { AgentNodeConfig } from "@/modules/workflows/lib/schema";
import { getToolsForAgent } from "@/modules/tools/lib/registry";
import type { RunEvent } from "./run-agent";

type RunAgentNodeOptions = {
  config: AgentNodeConfig;
  history: { role: string; content: string }[];
  userMessage: string;
  userId: string;
  maxToolCalls: number;
  onEvent: (event: RunEvent) => void;
};

type StreamableChatModel = {
  stream(input: BaseMessage[]): Promise<AsyncIterable<AIMessageChunk>>;
};

export async function runAgentNode({
  config,
  history,
  userMessage,
  userId,
  maxToolCalls,
  onEvent,
}: RunAgentNodeOptions) {
  const isGemini = config.modelId.toLowerCase().startsWith("gemini");

  const apiKey = isGemini
    ? process.env.GOOGLE_API_KEY
    : process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error(
      isGemini
        ? "Add GOOGLE_API_KEY to .env to use Gemini models."
        : "Add OPENAI_API_KEY to .env to use OpenAI models."
    );
  }

  const tools = await getToolsForAgent(config, userId);

  let modelWithTools: StreamableChatModel;

  if (isGemini) {
    const model = new ChatGoogleGenerativeAI({
      model: config.modelId,
      apiKey,
    });

    const runnable =
      tools.length > 0 ? model.bindTools(tools) : model;

    modelWithTools = runnable as unknown as StreamableChatModel;
  } else {
    const model = new ChatOpenAI({
      model: config.modelId,
      apiKey,
    });

    const runnable =
      tools.length > 0 ? model.bindTools(tools) : model;

    modelWithTools = runnable as unknown as StreamableChatModel;
  }

  const messages: BaseMessage[] = [
    new SystemMessage(config.instructions),
    ...history.map((m) =>
      m.role === "user"
        ? new HumanMessage(m.content)
        : new AIMessage(m.content)
    ),
    new HumanMessage(userMessage),
  ];

  let toolCallCount = 0;
  let finalText = "";

  while (true) {
    let response: AIMessageChunk | undefined;

    for await (const chunk of await modelWithTools.stream(messages)) {
      response = response ? response.concat(chunk) : chunk;

      if (chunk.text) {
        finalText += chunk.text;
        onEvent({ type: "text_delta", text: chunk.text });
      }
    }

    if (!response) {
      throw new Error("The model returned an empty response");
    }

    messages.push(response);

    const toolCalls = response.tool_calls ?? [];

    if (toolCalls.length === 0) {
      return finalText;
    }

    for (const call of toolCalls) {
      toolCallCount++;

      if (toolCallCount > maxToolCalls) {
        throw new Error(
          `Too many tool calls (limit is ${maxToolCalls})`
        );
      }

      onEvent({
        type: "tool_started",
        tool: call.name,
        input: call.args,
      });

      const matchedTool = tools.find(
        (tool) => tool.name === call.name
      );

      let output = "Tool not found";

      if (matchedTool) {
        try {
          output = String(await matchedTool.invoke(call.args));
        } catch (err) {
          output =
            err instanceof Error ? err.message : "Tool failed";
        }
      }

      onEvent({
        type: "tool_completed",
        tool: call.name,
        output,
      });

      messages.push(
        new ToolMessage({
          content: output,
          tool_call_id: call.id ?? call.name,
        })
      );
    }
  }
}
