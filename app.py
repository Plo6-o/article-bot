import os
import re
import gradio as gr
from openai import OpenAI
from dashscope import ImageSynthesis

# ---------- 从环境变量读取密钥（部署时通过 web 后台写入） ----------
DEEPSEEK_KEY = os.environ.get("DEEPSEEK_API_KEY")
ALIYUN_KEY = os.environ.get("ALIYUN_API_KEY")

if not DEEPSEEK_KEY or not ALIYUN_KEY:
    raise RuntimeError("环境变量 DEEPSEEK_API_KEY 或 ALIYUN_API_KEY 未设置")

client = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com/v1")

# ---------- 五段核心技能提示词 ----------
SKILL_PROMPTS = {
    "起标题": """你是一位资深自媒体标题大师，擅长创作让人忍不住点击的爆款标题。
你的任务是根据用户提供的主题，生成5个不同风格的标题。
要求：
- 包含数字式、悬念式、对比式、利益式、情感式等不同风格
- 每个标题不超过30字
- 适合在今日头条、百家号等平台发布
- 直接列出5个标题，用序号标注，不用额外解释""",
    "选标题": """你是一位数据分析师兼内容策划，擅长评估标题的传播潜力。
用户会提供几个备选标题，请你分析每个标题的优缺点，并推荐最佳的一个。
分析维度：点击吸引力、目标受众匹配度、平台算法友好度、搜索SEO潜力。
最终给出明确推荐，并说明理由。""",
    "大纲生成": """你是一位逻辑严谨的内容策划师，擅长搭建文章结构。
用户会提供一个文章标题，请你生成一个详细的大纲。
要求：
- 采用金字塔结构：开头引入 → 分论点展开（3-4点） → 结尾总结升华
- 每个分论点下再列出2-3个小要点
- 注明每个部分大概需要多少字数
- 整体结构清晰，逻辑递进""",
    "正文撰写": """你是一位拥有10年经验的自媒体写手，文风接地气、有温度。
用户会提供一个文章大纲（或标题和要点），请你撰写完整的正文。
要求：
- 语言口语化，像朋友聊天一样自然
- 开头3秒内抓住读者，用故事/痛点/悬念开场
- 段落短小，每段不超过4行，多用短句
- 适当使用加粗、小标题等排版技巧（用Markdown格式，**加粗**、##小标题）
- 结尾引导互动（点赞、评论、转发）
- 全文控制在1200-1800字""",
    "内容优化": """你是一位严格的内容审校编辑，擅长把普通文章打磨成爆款。
用户会提供一段文章内容，请你进行优化。
优化方向：
- 标题是否足够吸引人，如有需要可建议修改
- 开头是否在3秒内抓住注意力
- 段落是否过长，句子是否拗口
- 是否有错别字、语病、逻辑漏洞
- 结尾是否有互动引导
请直接输出优化后的全文，保持Markdown排版。"""
}


# ---------- API 封装 ----------
def call_ai(system_prompt, user_input, temperature=0.8, max_tokens=4000):
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content


def generate_image_from_text(prompt, n=1, negative_prompt=""):
    if not negative_prompt:
        negative_prompt = "low quality, blurry, distorted face, bad anatomy, extra fingers, text, watermark, signature, chaotic background, gloomy, scary"
    try:
        response = ImageSynthesis.call(
            api_key=ALIYUN_KEY,
            model="wanx2.1-t2i-turbo",
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size="1024*1024"
        )
        if response.status_code == 200:
            return [img.url for img in response.output.results]
    except Exception as e:
        print(f"图片生成失败: {e}")
    return []


def generate_illustration_prompts(article_snippet):
    system_prompt = (
        "你是一位专业的AI漫画插画提示词工程师。请根据下面的文章内容，"
        "生成三组用于创作高质量漫画插画的英文提示词（prompt）。"
        "每组提示词必须严格遵守以下格式："
        "`[画面描述] :: [风格定义] :: [光影与色调]`"
        "**具体要求：**"
        "1. **封面图**：提炼文章核心主题，创造一个引人注目、简洁有力的视觉概念。"
        "2. **内容插图**：选择文章中的一个关键论点或场景进行可视化。"
        "3. **结尾图**：创造一个表达总结、希望或行动召唤的视觉画面。"
        "**风格要求：** - 整体风格为现代扁平化矢量插画风格，minimalist, geometric。"
    )
    text = call_ai(system_prompt, article_snippet[:2000], temperature=0.7, max_tokens=500)
    prompts = re.findall(r'\d+\.\s*(.*?)(?=\d+\.|\Z)', text, re.DOTALL)
    if len(prompts) < 3:
        prompts = [
            "A blogger writing with AI, modern flat vector illustration, minimalist, geometric, vibrant colors, soft lighting, warm and inspiring",
            "A person upgrading their skills with technology, flat vector illustration, modern design, clean and sharp, bright studio lighting",
            "Happy people achieving success, flat illustration, corporate Memphis style, high quality, warm and bright, hopeful atmosphere"
        ]
    return [p.strip() for p in prompts[:3]]


# ---------- 文章生成工作流 ----------
def article_workflow(topic):
    # 起标题
    raw_titles = call_ai(SKILL_PROMPTS["起标题"], topic, temperature=0.9)
    # 选标题
    best_title = call_ai(SKILL_PROMPTS["选标题"], raw_titles, temperature=0.5)
    # 大纲
    outline = call_ai(SKILL_PROMPTS["大纲生成"], best_title, temperature=0.7)
    # 正文
    draft = call_ai(SKILL_PROMPTS["正文撰写"], outline, temperature=0.8, max_tokens=4000)
    # 优化
    final_article = call_ai(SKILL_PROMPTS["内容优化"], draft, temperature=0.6, max_tokens=4000)

    # 生成插图
    ill_prompts = generate_illustration_prompts(final_article[:2000])
    image_urls = []
    for prompt in ill_prompts:
        urls = generate_image_from_text(prompt, n=1)
        if urls:
            image_urls.append(urls[0])

    # 把图片嵌入 Markdown
    final_with_images = final_article
    if image_urls:
        final_with_images = f"![封面]({image_urls[0]})\n\n{final_with_images}"
        if len(image_urls) >= 2:
            parts = final_with_images.split('\n\n')
            mid = len(parts) // 2
            parts.insert(mid, f"![插图]({image_urls[1]})")
            final_with_images = '\n\n'.join(parts)
        if len(image_urls) >= 3:
            final_with_images += f"\n\n![结尾图]({image_urls[2]})"

    return final_with_images


# ---------- Gradio 界面 ----------
with gr.Blocks(title="AI 文章生产线") as demo:
    gr.Markdown("# ✍️ AI 文章生产线（配图版）")
    gr.Markdown("输入一个选题，AI 自动完成：起标题 → 大纲 → 正文 → 优化，并生成三张高质插画。")

    with gr.Row():
        topic_input = gr.Textbox(label="文章选题", placeholder="例如：普通人如何用AI在一年内提升自己的收入", scale=3)
        submit_btn = gr.Button("🚀 一键生成文章", variant="primary", scale=1)

    output_article = gr.Markdown(label="生成的文章（含配图）")

    submit_btn.click(
        fn=article_workflow,
        inputs=topic_input,
        outputs=output_article
    )

if __name__ == "__main__":
    demo.launch()