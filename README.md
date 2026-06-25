# OpenAI 接口适配：Chat Completions 转 Images Generations / Edits

一个轻量级 OpenAI 兼容适配器，用于只支持 `/v1/images/generations` 和 `/v1/images/edits` 的文生图/图生图模型。

它对外暴露 `/v1/chat/completions`，因此现有代码可以继续使用：

```python
response = client.chat.completions.create(...)
```

## 运行

```bash
cp .env.example .env
# 修改 ADAPTER_API_KEY 和 PROVIDER_* 配置
docker compose --env-file .env up --build
```

## Provider 配置

在 `.env` 中使用前缀式环境变量配置供应商，每个 provider 一组，复制改名即可新增：

```env
# Provider: providera
PROVIDER_providera_BASE_URL=https://api.example.com/v1
PROVIDER_providera_API_KEY=sk-xxx
PROVIDER_providera_MODELS=gpt-image-2:1672,fast-image
PROVIDER_providera_TIMEOUT=30
```

**MODELS 格式**：逗号分隔，每项为 `模型名` 或 `模型名:max_pixels`

- `max_pixels` 表示单边最大像素数，用于根据宽高比自动计算图片尺寸
- 例如 `1672` 表示最大面积 1672×1672，16:9 时映射为 1672×940

## 模型路由

使用 `provider/model` 格式调用模型：

```json
{
  "model": "providera/gpt-image-2",
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "生成一个蓝色幻灯片背景"}]}
  ],
  "modalities": ["text", "image"]
}
```

- 纯文本请求 → `/v1/images/generations`
- 包含 `image_url` 的请求 → `/v1/images/edits`

## 尺寸控制

支持多种方式指定图片尺寸：

1. **直接在 prompt 中写**：`"画一张图，1024x1536"` 或 `"1024*1024"`
2. **宽高比**：`"比例16:9"`, `"4比3"`, `"16x9"`
3. **extra_body 参数**：`"extra_body": {"size": "1024x1024"}` 或 `"extra_body": {"aspect_ratio": "16:9"}`
4. **默认**：`1024x1024`

## API 端点

| 端点 | 说明 |
|------|------|
| `GET /health` | 健康检查 |
| `GET /v1/models` | 列出所有可用模型 |
| `POST /v1/chat/completions` | 核心端点，转换并代理图像生成请求 |
