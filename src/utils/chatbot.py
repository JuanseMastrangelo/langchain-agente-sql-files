import os
from typing import List, Tuple
from utils.load_config import LoadConfig
from langchain_community.utilities import SQLDatabase
from langchain.chains import create_sql_query_chain
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from sqlalchemy import create_engine
from langchain_community.agent_toolkits import create_sql_agent
from utils.hybrid_agent.hybrid_qa_agent import HybridQAAgent
import langchain
langchain.debug = True

APPCFG = LoadConfig()


class ChatBot:
    """
    A ChatBot class capable of responding to messages using different modes of operation.
    It can interact with SQL databases, leverage language chain agents for Q&A,
    and use embeddings for Retrieval-Augmented Generation (RAG) with ChromaDB.
    """
    @staticmethod
    def respond(chatbot: List, message: str, chat_type: str, app_functionality: str) -> Tuple:
        """
        Respond to a message based on the given chat and application functionality types.

        Args:
            chatbot (List): A list representing the chatbot's conversation history.
            message (str): The user's input message to the chatbot.
            chat_type (str): Describes the type of the chat (interaction with SQL DB or RAG).
            app_functionality (str): Identifies the functionality for which the chatbot is being used (e.g., 'Chat').

        Returns:
            Tuple[str, List, Optional[Any]]: A tuple containing an empty string, the updated chatbot conversation list,
                                             and an optional 'None' value. The empty string and 'None' are placeholder
                                             values to match the required return type and may be updated for further functionality.
                                             Currently, the function primarily updates the chatbot conversation list.
        """
        if app_functionality == "Chat":
            # If we want to use langchain agents for Q&A with our PostgreSQL DB
            if chat_type == "Q&A with stored SQL-DB":
                try:
                    db = SQLDatabase.from_uri(APPCFG.postgres_connection_string)
                    execute_query = QuerySQLDataBaseTool(db=db)
                    write_query = create_sql_query_chain(
                        APPCFG.langchain_llm, db)
                    answer_prompt = PromptTemplate.from_template(
                        APPCFG.agent_llm_system_role)
                    answer = answer_prompt | APPCFG.langchain_llm | StrOutputParser()
                    chain = (
                        RunnablePassthrough.assign(query=write_query).assign(
                            result=itemgetter("query") | execute_query
                        )
                        | answer
                    )
                    response = chain.invoke({"question": message})
                except Exception as e:
                    chatbot.append(
                        (message, f"Error connecting to PostgreSQL database: {str(e)}. Please check your database connection settings."))
                    return "", chatbot, None
            # If we want to use langchain agents for Q&A with our PostgreSQL DB for CSV/XLSX files
            elif chat_type == "Q&A with Uploaded CSV/XLSX SQL-DB" or chat_type == "Q&A with stored CSV/XLSX SQL-DB":
                try:
                    engine = create_engine(APPCFG.postgres_connection_string)
                    db = SQLDatabase(engine=engine)
                    print(f"Connected to PostgreSQL database: {APPCFG.postgres_db}")
                    print(db.dialect)
                    print(db.get_usable_table_names())
                    agent_executor = create_sql_agent(
                        APPCFG.langchain_llm, db=db, agent_type="openai-tools", verbose=True,
                        prefix=APPCFG.sql_agent_system_prompt,
                        max_iterations=15,
                        early_stopping_method="generate",
                        handle_parsing_errors=True)
                    response = agent_executor.invoke({"input": message})
                    response = response["output"]
                except Exception as e:
                    chatbot.append(
                        (message, f"Error connecting to PostgreSQL database: {str(e)}. Please check your database connection settings."))
                    return "", chatbot, None

            elif chat_type == "RAG with stored CSV/XLSX ChromaDB":
                try:
                    response = APPCFG.openai_client.embeddings.create(
                        input=message,
                        model=APPCFG.embedding_model_name
                    )
                    query_embeddings = response.data[0].embedding
                    vectordb = APPCFG.chroma_client.get_collection(
                        name=APPCFG.collection_name)
                    results = vectordb.query(
                        query_embeddings=query_embeddings,
                        n_results=APPCFG.top_k
                    )
                    prompt = f"User question: {message} \n\n Search results:\n {results}"

                    messages = [
                        {"role": "system", "content": str(
                            APPCFG.rag_llm_system_role
                        )},
                        {"role": "user", "content": prompt}
                    ]
                    llm_response = APPCFG.openai_client.chat.completions.create(
                        model=APPCFG.model_name,
                        messages=messages
                    )
                    response = llm_response.choices[0].message.content
                except Exception as e:
                    chatbot.append(
                        (message, f"Error with RAG: {str(e)}. Please check your ChromaDB connection."))
                    return "", chatbot, None

            elif chat_type == "Hybrid Q&A (SQL + Qdrant)":
                try:
                    # Initialize hybrid agent
                    hybrid_agent = HybridQAAgent(APPCFG)
                    print("🔗 Hybrid Agent initialized with PostgreSQL + Qdrant")
                    
                    # Answer question using hybrid approach
                    response = hybrid_agent.answer_question(message)
                    
                except Exception as e:
                    chatbot.append(
                        (message, f"Error with hybrid agent: {str(e)}. Please check your database and Qdrant connections."))
                    return "", chatbot, None

            # Get the `response` variable from any of the selected scenarios and pass it to the user.
            chatbot.append(
                (message, response))
            return "", chatbot
        else:
            pass
