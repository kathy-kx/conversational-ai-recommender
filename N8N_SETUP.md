# N8N Configuration Steps (Docker Self-hosted)

## Part 1: 本地 FastAPI 服务

### 1.1 安装依赖
```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 1.2 启动 FastAPI 服务
```bash
uvicorn fastapi_app:app --reload --port 8000 --host 0.0.0.0
```

### 1.3 测试 API
```bash
# 测试根路由
curl http://localhost:8000/

# 测试推荐
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query": "Harry Potter", "top_n": 3}'
```

---

## Part 2: N8N Docker 配置

### 2.1 启动 N8N Docker
```bash
docker run -d \
  --name n8n \
  -p 5678:5678 \
  -v n8n_data:/home/node/.n8n \
  n8nio/n8n
```

### 2.2 访问 N8N
打开浏览器: http://localhost:5678

---

## Part 3: N8N Chatbot Workflow 配置

### 3.1 创建 Workflow

1. 打开 N8N → "New Workflow"
2. 添加 **Chat Trigger** 节点（"On chat message"）

### 3.2 添加 AI Agent

1. 添加 **AI Agent** 节点
2. 配置 **Chat Model**（需要OpenAI API Key）
3. 添加 **Chat Memory**（如果AI Agent支持）

### 3.3 添加 HTTP Request Tool

在 AI Agent 的 Tools 中添加：

#### Tool: recommend_books
```
Name: recommend_books
Description: Search and recommend books based on user query and preferences. Call this when the user asks for book recommendations.
URL: http://host.docker.internal:8000/recommend
Method: POST
Body Content Type: JSON
Body:
{
  "query": "={{ $fromAI('query', 'The user search query, e.g. a book title, author, or topic') }}",
  "preferred_genres": "={{ $fromAI('preferred_genres', 'List of genres the user likes, e.g. [\"fiction\",\"history\"]', 'array') }}",
  "disliked_genres": "={{ $fromAI('disliked_genres', 'List of genres to exclude, e.g. [\"romantic\"]', 'array') }}",
  "reading_level": "={{ $fromAI('reading_level', 'Reading level: beginner, intermediate, or advanced. Use null if not specified.') }}",
  "top_n": 5
}
```

> **注意**：`$fromAI()` 是 N8N AI Agent Tool 专用语法，让 AI 自动填入参数值。普通 HTTP 节点里不能用此语法。  
> `host.docker.internal` 让 Docker 容器访问宿主机 localhost（Mac/Windows Docker Desktop 均支持）。

#### Tool: get_genres (optional)
```
Name: get_genres
Description: Get the list of all available book genres in the database.
URL: http://host.docker.internal:8000/genres
Method: GET
```

---

## Part 4: System Prompt 配置

在 AI Agent 的 System Prompt 中添加：

```
You are a book recommendation assistant.

When the user mentions preferences, extract them:
- Genre: "I like sci-fi" → preferred_genres: ["sci-fi"]
- Negative: "I don't like mystery" → disliked_genres: ["mystery"]
- Author: "I love Asimov" → liked_authors: ["Asimov"]
- Level: "beginner books" → reading_level: "beginner"

Available genres: fiction, history, military, travel, romantic, medical, business, scientific, psychology, biography, mystery, thriller, horror, fantasy, sci-fi, self-help

When user asks for recommendations, call the recommend_books tool with appropriate filters.
```

---

## Part 5: 如果没有 Session Memory（用 Code 节点实现）

如果 AI Agent 不支持 Memory 节点，用 **Code 节点**手动处理：

### 5.1 Workflow 结构
```
Chat Trigger → AI Agent → Code节点(更新记忆) → 回复用户
              ↑
         HTTP Request Tool
```

### 5.2 Code节点处理偏好提取
```javascript
// 从用户消息中提取偏好
const msg = $input.first().json.userMessage || '';
const result = {
  userMessage: msg,
  preferred_genres: [],
  disliked_genres: []
};

const lowerMsg = msg.toLowerCase();

// 提取genre偏好
const genres = ['sci-fi', 'fantasy', 'mystery', 'romance', 'history', 'horror', 'thriller'];
genres.forEach(g => {
  if (lowerMsg.includes('like') && lowerMsg.includes(g)) {
    result.preferred_genres.push(g);
  }
  if (lowerMsg.includes("don't like") || lowerMsg.includes('not like')) {
    if (lowerMsg.includes(g)) {
      result.disliked_genres.push(g);
    }
  }
});

return { json: result };
```

### 5.3 HTTP Request Body 配置
```json
{
  "query": "{{ $json.userMessage }}",
  "preferred_genres": {{ JSON.stringify($json.preferred_genres || []) }},
  "disliked_genres": {{ JSON.stringify($json.disliked_genres || []) }},
  "reading_level": null,
  "top_n": 5
}
```

---

## Part 6: 测试

### 6.1 本地测试

1. 启动 FastAPI: `uvicorn fastapi_app:app --reload --port 8000 --host 0.0.0.0`
2. 确认 N8N Docker 运行中
3. 在 N8N Chat 窗口测试

### 6.2 测试用例

| 对话 | 预期行为 |
|------|----------|
| "I like sci-fi" | 解析出偏好 |
| "Show me some books" | 返回推荐 |
| "I don't like mystery" | 解析出不偏好 |

### 6.3 如果 N8N 访问不到 FastAPI

检查：
1. FastAPI 是否用 `--host 0.0.0.0` 启动
2. Docker是否能解析 `host.docker.internal`
3. 防火墙是否挡住5678端口

---

## Part 7: 导出与提交

### 7.1 导出 Workflow
1. 打开 workflow → 右上角 "..."
2. Export → Download JSON

### 7.2 提交文件清单
```
├── fastapi_app.py
├── spacy_ner.py
├── integrated_api.py
├── requirements.txt
├── N8N_SETUP.md
├── User_Guide.md
└── workflow.json (N8N导出)
```
