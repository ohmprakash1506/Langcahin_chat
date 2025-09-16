import asyncio
import logging
import json
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage

# Set up logging
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")

async def main():
    # 1. Set up the MCP client
    mcp_client = MultiServerMCPClient(
        {
            "fakestore_tools": {
                "url": "http://127.0.0.1:3001/mcp",
                "transport": "streamable_http",
            }
        }
    )

    # 2. Fetch and inspect tools/resources
    try:
        logging.info("Fetching tools from MCP server...")
        tools = await mcp_client.get_tools()
        logging.info(f"Fetched {len(tools)} tools/resources")
        print("Available tools/resources:")
        for tool in tools:
            print(f"- Name: {tool.name}")
            print(f"  Description: {tool.description}")
            schema = (
                tool.args_schema.schema() if hasattr(tool.args_schema, "schema")
                else tool.args_schema if tool.args_schema
                else "No schema"
            )
            print(f"  Args Schema: {schema}")
            print()
    except Exception as e:
        logging.error(f"Failed to fetch tools: {str(e)}")
        raise

    # 3. Set up the Ollama chat model
    try:
        llm = ChatOllama(
            model="mistral",
            base_url="http://localhost:11434",
            temperature=0.3,
            verbose=True  # Debug LLM processing
        )
        logging.info("Ollama LLM initialized")
    except Exception as e:
        logging.error(f"Failed to initialize Ollama LLM: {str(e)}")
        raise

    # 4. Create the agent
    try:
        agent = create_react_agent(llm, tools)  # Removed verbose=True
        logging.info("Agent created successfully")
    except Exception as e:
        logging.error(f"Failed to create agent: {str(e)}")
        raise

    # 5. Async chat loop with conversation history
    messages = []
    print("Chatbot ready. Type 'exit' to quit.")
    print("Try queries like: 'List all users', 'Get details for user ID 1', 'Create a new user with email test@example.com', 'Delete user with ID 1'")
    while True:
        user_input = await asyncio.get_event_loop().run_in_executor(None, input, "You: ")
        if user_input.lower() in ("exit", "quit"):
            break

        # Add user message to history
        messages.append(HumanMessage(content=user_input))

        # Agent invocation
        try:
            logging.info(f"Processing user input: {user_input}")
            response = await agent.ainvoke({"messages": messages})
            logging.debug(f"Raw agent response: {response}")

            # Log all messages in the response
            for msg in response["messages"]:
                logging.debug(f"Message: type={msg.type}, content={msg.content}")

            final_message = response["messages"][-1].content
            if not final_message:
                logging.warning("Final message is empty")
                print("Bot: No response received. Check server logs or try rephrasing the query.")
                continue

            # Format responses
            try:
                data = json.loads(final_message)
                if isinstance(data, list):  # Likely 'users' or a tool returning a list
                    print("Bot: List response:")
                    for item in data[:3]:
                        if "email" in item:  # For 'users' resource
                            print(f"- ID: {item.get('id', 'N/A')}, Email: {item.get('email', 'N/A')}")
                        elif "title" in item:  # For hypothetical product tool
                            print(f"- Product: {item.get('title', 'N/A')}, Price: {item.get('price', 'N/A')}")
                        else:
                            print(f"- Item: {item}")
                    if len(data) > 3:
                        print(f"... and {len(data) - 3} more items")
                elif isinstance(data, dict):  # Likely 'user' or 'createUser'
                    print("Bot: Details:")
                    if "email" in data:
                        print(f"- ID: {data.get('id', 'N/A')}")
                        print(f"- Email: {data.get('email', 'N/A')}")
                        print(f"- Name: {data.get('username', 'N/A')}")
                    else:
                        print(f"- Data: {data}")
                else:
                    print("Bot:", final_message)  # Non-object/list JSON
            except json.JSONDecodeError:
                # Handle non-JSON responses (e.g., deleteUser success message)
                if "delete" in user_input.lower() and "user" in user_input.lower():
                    print("Bot: User deletion requested. Response:", final_message)
                else:
                    print("Bot:", final_message)
            except Exception as e:
                logging.error(f"Error parsing response: {str(e)}")
                print(f"Bot: Error processing response: {str(e)}")

            # Add assistant message to history
            messages.append(AIMessage(content=final_message))
            logging.info("Response sent to user")
        except Exception as e:
            logging.error(f"Agent invocation failed: {str(e)}")
            print(f"Error: Failed to process request: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())