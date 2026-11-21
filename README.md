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

在 `.env` 中使用前缀式环境变量配置供应商，每个 provider 两行，复制改名即可新增：

```env
# Provider: providera
PROVIDER_providera_BASE_URL=https://api.example.com/v1
PROVIDER_providera_API_KEY=sk-xxx
PROVIDER_providera_TIMEOUT=30
```

不需要预先配置模型列表，请求时直接指定即可。

## 模型路由

使用 `provider/model` 格式调用模型，可选用 `:max_pixels` 后缀控制最大尺寸，以及 `/options` 后缀指定适配参数（多个参数用英文逗号分隔，目前支持 `b64_json`）：

```json
{
  "model": "providera/gpt-image-2",
  "messages": [
    {"role": "user", "content": "生成一个蓝色幻灯片背景，比例16:9"}
  ]
}
```

带 `max_pixels` 的示例（单边最大 1920px，16:9 映射为 1920x1080）：

```json
{
  "model": "providera/gpt-image-2:1920",
  "messages": [
    {"role": "user", "content": "生成一个蓝色幻灯片背景，比例16:9"}
  ]
}
```

带 `b64_json` 转换参数的示例（将上游返回的 `data[].url` 图片链接自动下载并转换为 `data:image/<mime>;base64,...` 返回）：

```json
{
  "model": "providera/gpt-image-2:1920/b64_json",
  "messages": [
    {"role": "user", "content": "生成一个蓝色幻灯片背景，比例16:9"}
  ]
}
```

- `provider/model/b64_json` 也可省略 `:max_pixels` 直接使用
- 若上游已直接返回 `b64_json`，适配器会自动识别实际图片格式（PNG / JPEG / WebP 等）并包装为对应的 `data:image/<mime>;base64,...`
- 纯文本请求 → `/v1/images/generations`
- 包含 `image_url` 的请求 → `/v1/images/edits`

## 尺寸控制

支持多种方式指定图片尺寸：

1. **直接在 prompt 中写**：`"画一张图，1024x1536"` 或 `"1024*1024"`
2. **宽高比**：`"比例16:9"`, `"4比3"`, `"16x9"`
3. **extra_body 参数**：`"extra_body": {"size": "1024x1024"}` 或 `"extra_body": {"aspect_ratio": "16:9"}`
4. **默认**：`1024x1024`

## 安全限制

| 限制项 | 默认值 |
|--------|--------|
| 请求体大小 | 50MB |
| 单张图片大小 | 50MB |
| 最大消息数 | 100 |
| 最大图片数 | 10 |

## API 端点

| 端点 | 说明 |
|------|------|
| `GET /health` | 健康检查 |
| `GET /v1/models` | 列出所有可用 provider |
| `POST /v1/chat/completions` | 核心端点，转换并代理图像生成请求 |
