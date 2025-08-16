# Hybrid Q&A Agent with LangGraph

This application has been refactored to use **LangGraph** and **LangSmith** for building a sophisticated hybrid Q&A agent that combines PostgreSQL database queries with Qdrant vector search.

## 🚀 Features

- **LangGraph Workflow**: Uses LangGraph to orchestrate complex multi-step reasoning workflows
- **LangSmith Integration**: Comprehensive logging and tracing of agent interactions
- **Hybrid Search**: Combines structured data (PostgreSQL) with document search (Qdrant)
- **Smart Question Analysis**: Automatically determines which data sources to query
- **Modern UI**: Clean Gradio interface for easy interaction

## 🏗️ Architecture

The application uses a **LangGraph workflow** with the following nodes:

1. **Question Analysis**: Determines if the question needs database queries, document search, or both
2. **Database Query**: Executes SQL queries against PostgreSQL using LangChain SQL agent
3. **Document Search**: Searches Qdrant vector database for relevant documents
4. **Answer Generation**: Combines results from both sources to generate comprehensive answers

## 📋 Prerequisites

- Python 3.8+
- PostgreSQL database
- Qdrant vector database
- OpenAI API key
- LangSmith API key (optional, for logging)

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   Create a `.env` file with the following variables:
   ```env
   # OpenAI Configuration
   OPENAI_API_KEY=your_openai_api_key
   gpt_deployment_name=gpt-4
   embed_deployment_name=text-embedding-ada-002
   
   # PostgreSQL Configuration
   POSTGRES_HOST=localhost
   POSTGRES_PORT=5432
   POSTGRES_DB=your_database_name
   POSTGRES_USER=your_username
   POSTGRES_PASSWORD=your_password
   
   # Qdrant Configuration
   QDRANT_HOST=localhost
   QDRANT_PORT=6333
   QDRANT_API_KEY=your_qdrant_api_key
   QDRANT_COLLECTION_NAME=your_collection_name
   
   # LangSmith Configuration (Optional)
   LANGSMITH_API_KEY=your_langsmith_api_key
   LANGSMITH_PROJECT=hybrid-qa-agent
   ```

## 🚀 Usage

### Running the Application

1. **Start the Gradio interface**:
   ```bash
   cd src
   python app.py
   ```

2. **Open your browser** and navigate to the provided URL (usually `http://localhost:7860`)

3. **Ask questions** in the chat interface. The agent will automatically:
   - Analyze your question type
   - Query PostgreSQL for structured data
   - Search Qdrant for relevant documents
   - Combine both sources to provide comprehensive answers

### Testing the Agent

Run the test script to verify everything is working:

```bash
python test_langgraph_agent.py
```

## 🔧 Configuration

### Database Schema

The application expects a PostgreSQL database with the following tables:
- `Asset`: Asset definitions (currencies, etc.)
- `Stock`: System stock levels
- `ClientBalance`: Client account balances
- `Transaction`: Transaction records
- `TransactionDetail`: Transaction details
- `User`: System users
- `Client`: System clients

### Qdrant Setup

1. **Start Qdrant**:
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

2. **Create a collection** and upload your documents with embeddings

3. **Configure the collection name** in your environment variables

## 📊 LangSmith Monitoring

With LangSmith integration, you can:

- **Monitor agent performance** in real-time
- **Trace execution flows** through the LangGraph workflow
- **Debug issues** with detailed logs
- **Analyze response quality** and improve prompts

Access your LangSmith dashboard at: https://smith.langchain.com

## 🏗️ Project Structure

```
├── src/
│   ├── app.py                          # Main Gradio application
│   ├── utils/
│   │   ├── load_config.py              # Configuration management
│   │   ├── chatbot.py                  # Chat interface logic
│   │   ├── langgraph_agent.py          # LangGraph hybrid agent
│   │   ├── upload_file.py              # File upload handling
│   │   └── ui_settings.py              # UI configuration
├── configs/
│   └── app_config.yml                  # Application configuration
├── requirements.txt                    # Python dependencies
├── test_langgraph_agent.py            # Test script
└── README_LANGGRAPH.md                # This file
```

## 🔄 Workflow

1. **User Input**: User asks a question in the chat interface
2. **Question Analysis**: Agent analyzes the question to determine required data sources
3. **Parallel Processing**: 
   - Database queries are executed against PostgreSQL
   - Document search is performed in Qdrant
4. **Result Combination**: Results from both sources are intelligently combined
5. **Answer Generation**: Final comprehensive answer is generated and returned

## 🎯 Example Questions

The agent can handle various types of questions:

- **Database-focused**: "¿Cuánto stock tengo?", "¿Cuál es el saldo de cuenta corriente?"
- **Document-focused**: "¿Cuáles son las políticas de la empresa?", "¿Dónde están las oficinas?"
- **Hybrid**: "¿Cuál es el stock actual y qué políticas rigen su gestión?"

## 🐛 Troubleshooting

### Common Issues

1. **Database Connection Error**:
   - Verify PostgreSQL is running
   - Check connection string in environment variables
   - Ensure database schema matches expectations

2. **Qdrant Connection Error**:
   - Verify Qdrant is running on the correct port
   - Check collection name and API key
   - Ensure documents are properly indexed

3. **LangSmith Issues**:
   - Verify API key is correct
   - Check project name configuration
   - Ensure internet connectivity

### Debug Mode

Enable debug mode by setting:
```python
import langchain
langchain.debug = True
```

## 🔮 Future Enhancements

- **Multi-modal support**: Add image and document processing
- **Advanced caching**: Implement result caching for better performance
- **Custom workflows**: Allow users to define custom LangGraph workflows
- **Analytics dashboard**: Built-in performance monitoring
- **API endpoints**: REST API for integration with other systems

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For support and questions:
- Create an issue in the repository
- Check the LangSmith logs for detailed error information
- Review the LangGraph documentation: https://langchain-ai.github.io/langgraph/