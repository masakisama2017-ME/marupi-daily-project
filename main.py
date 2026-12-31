import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import feedparser
import requests
from apify_client import ApifyClient
from dateutil import parser as date_parser
from google import genai
from google.genai import types

# ==========================================
# 基本設定（必要に応じて書き換え可能）
# ==========================================
JST = timezone(timedelta(hours=9))
LOOKBACK_HOURS = int(os.getenv("LOOKBACK_HOURS", "24"))
SEND_IF_EMPTY = os.getenv("SEND_IF_EMPTY", "false").lower() == "true"
ENABLE_GEMINI_SEARCH = os.getenv("ENABLE_GEMINI_SEARCH", "true").lower() == "true"

TARGET_CONFIG = {
    "name": "まるぴ（ゼロイチファミリア所属）",
    "youtube_channel_id": os.getenv("YOUTUBE_CHANNEL_ID", "UCqxBM_bCWuYIm13ZLN1eCBQ"),
    "x_username": os.getenv("X_USERNAME", "marupi_8989"),
    "x_user_id": os.getenv("X_USER_ID", ""),
    "instagram_username": os.getenv("INSTAGRAM_USERNAME", "marupi_8989"),
    "tiktok_username": os.getenv("TIKTOK_USERNAME", "marupi_8989"),
    # GoogleニュースRSSの検索クエリ
    "news_query": os.getenv("NEWS_QUERY", '"まるぴ" when:1d'),
}

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_dt_utc(value: Any) -> datetime | None:
    """ISO文字列・Unixタイムスタンプ等をUTCのdatetimeへ変換する。"""
    if not value:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)
        dt = date_parser.parse(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def fmt_jst(dt: datetime) -> str:
    return dt.astimezone(JST).strftime("%m/%d %H:%M")


def extract_dataset_id(run: Any) -> str | None:
    """ApifyのRun返り値（dict / Runオブジェクト両対応）からdataset IDを取得する。"""
    if not run:
        return None
    if isinstance(run, dict):
        return run.get("defaultDatasetId") or run.get("default_dataset_id")
    return getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId", None)


def resolve_redirect_url(url: str) -> str:
    """Gemini Grounding の中継URLを実記事URLへ解決する（失敗時は元URLを返す）。"""
    if not url or "grounding-api-redirect" not in url:
        return url
    try:
        res = requests.get(
            url,
            allow_redirects=True,
            timeout=8,
            stream=True,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        final_url = res.url
        res.close()
        return final_url or url
    except Exception:
        return url


# ==========================================
# 1. YouTube（公式RSS・無料）
# ==========================================
def fetch_youtube(since_utc: datetime) -> list[dict[str, str]]:
    channel_id = TARGET_CONFIG["youtube_channel_id"]
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    feed = feedparser.parse(url)
    items: list[dict[str, str]] = []

    for entry in feed.entries:
        published = parse_dt_utc(entry.get("published"))
        if published and published >= since_utc:
            items.append(
                {
                    "source": "YouTube",
                    "published_jst": fmt_jst(published),
                    "title": entry.get("title", ""),
                    "text": (entry.get("summary") or "")[:300],
                    "url": entry.get("link", ""),
                }
            )

    logger.info("YouTube: %d件取得", len(items))
    return items


# ==========================================
# 2. Googleニュース（公式RSS・無料）
# ==========================================
def fetch_google_news(since_utc: datetime) -> list[dict[str, str]]:
    query = quote(TARGET_CONFIG["news_query"])
    url = f"https://news.google.com/rss/search?q={query}&hl=ja&gl=JP&ceid=JP:ja"
    feed = feedparser.parse(url)
    items: list[dict[str, str]] = []

    for entry in feed.entries:
        published = parse_dt_utc(entry.get("published"))
        if published and published >= since_utc:
            source_name = ""
            if hasattr(entry, "source") and isinstance(entry.source, dict):
                source_name = entry.source.get("title", "")
            items.append(
                {
                    "source": f"ネットニュース({source_name})" if source_name else "ネットニュース",
                    "published_jst": fmt_jst(published),
                    "title": entry.get("title", ""),
                    "text": "",
                    "url": entry.get("link", ""),
                }
            )

    logger.info("Google News: %d件取得", len(items))
    return items


# ==========================================
# 3. Gemini Web検索（Grounding with Google Search）
# ==========================================
def fetch_gemini_web_search(since_utc: datetime) -> list[dict[str, str]]:
    if not ENABLE_GEMINI_SEARCH:
        logger.info("ENABLE_GEMINI_SEARCH=false のためGemini Web検索をスキップします。")
        return []

    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    now_jst = datetime.now(JST)
    since_jst = since_utc.astimezone(JST)

    prompt = f"""
ゼロイチファミリア所属のタレント「まるぴ」さんに関して、以下の対象期間内に新しく公開されたネット記事・Webニュース・プレスリリース・テレビ/ラジオ/配信/イベント出演告知・雑誌掲載情報をGoogle検索で徹底的に調べてください。

# 対象期間（JST）
{since_jst.strftime('%Y年%m月%d日 %H:%M')} 〜 {now_jst.strftime('%Y年%m月%d日 %H:%M')}

# 厳守ルール
1. 上記対象期間内に公開された・更新されたと確認できる新着情報のみを抽出すること。
2. 対象期間より前の古い記事、Wikipedia、単なるプロフィールページ、X/Instagram/TikTok/YouTubeの投稿そのものは含めないこと（SNS本体は別経路で取得済みのため）。
3. 「まるぴ」と同名の別人物・店舗・別トピックは完全に除外すること。
4. 対象期間内の該当情報が1件も見つからない場合は、必ず `NO_SEARCH_UPDATES` とだけ出力すること。
5. 見つかった場合は、各項目ごとに「公開日時（分かる範囲）」「媒体名」「見出し・要点（放送日・イベント日などの具体情報を含む）」を簡潔な箇条書きでまとめること。
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.0,
        ),
    )

    text = (response.text or "").strip()
    if not text or "NO_SEARCH_UPDATES" in text:
        logger.info("Gemini Web検索: 対象期間内の新着情報なし")
        return []

    # Groundingメタデータから実際の参照元URLとクエリを抽出
    sources_lines: list[str] = []
    seen_urls: set[str] = set()

    if response.candidates:
        meta = getattr(response.candidates[0], "grounding_metadata", None)
        if meta:
            queries = getattr(meta, "web_search_queries", None) or []
            if queries:
                logger.info("Gemini Web検索クエリ: %s", queries)

            chunks = getattr(meta, "grounding_chunks", None) or []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                if not web or not getattr(web, "uri", None):
                    continue
                resolved_url = resolve_redirect_url(web.uri)
                if resolved_url in seen_urls:
                    continue
                seen_urls.add(resolved_url)
                title = getattr(web, "title", "") or "記事リンク"
                sources_lines.append(f"- {title}: {resolved_url}")
                if len(sources_lines) >= 10:
                    break

    logger.info("Gemini Web検索: 参照元 %d件取得", len(sources_lines))

    # 参照元URLが1件も紐づいていない回答は信頼性が低いため除外
    if not sources_lines:
        logger.info("Gemini Web検索: 参照元URLが取得できなかったためスキップします。")
        return []

    combined_text = text + "\n\n【検索で取得した参照元URL一覧】\n" + "\n".join(sources_lines)

    return [
        {
            "source": "Gemini Web検索",
            "published_jst": fmt_jst(now_jst),
            "title": f"Web検索による新着ニュース・出演情報まとめ（参照元{len(sources_lines)}件）",
            "text": combined_text,
            "url": "",
        }
    ]


# ==========================================
# 4. X API v2（公式API・従量課金）
# ==========================================
def fetch_x(since_utc: datetime) -> list[dict[str, str]]:
    bearer_token = os.getenv("X_BEARER_TOKEN")
    if not bearer_token:
        logger.warning("X_BEARER_TOKEN 未設定のためX取得をスキップします。")
        return []

    headers = {"Authorization": f"Bearer {bearer_token}"}
    user_id = TARGET_CONFIG["x_user_id"]
    username = TARGET_CONFIG["x_username"]

    if not user_id:
        res_user = requests.get(
            f"https://api.x.com/2/users/by/username/{username}",
            headers=headers,
            timeout=20,
        )
        if not res_user.ok:
            logger.error("X API詳細エラー(ユーザー取得): %s %s", res_user.status_code, res_user.text)
            res_user.raise_for_status()
        user_id = res_user.json()["data"]["id"]
        logger.info("XユーザーID解決完了（SecretsのX_USER_IDに設定するとAPI節約可）: %s", user_id)

    params = {
        "start_time": since_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_results": 30,
        "tweet.fields": "created_at,text",
        # リポストとリプライを含めるためコメントアウト
        # "exclude": "retweets,replies",
        # リポストは拾いつつ、リプライだけ除外したい場合は下の # を外す
        # "exclude": "replies",
    }
    res = requests.get(
        f"https://api.x.com/2/users/{user_id}/tweets",
        headers=headers,
        params=params,
        timeout=20,
    )
    if not res.ok:
        logger.error("X API詳細エラー(ポスト取得): %s %s", res.status_code, res.text)
        res.raise_for_status()

    tweets = res.json().get("data", [])

    items: list[dict[str, str]] = []
    for tw in tweets:
        created = parse_dt_utc(tw.get("created_at"))
        if created and created >= since_utc:
            items.append(
                {
                    "source": "X",
                    "published_jst": fmt_jst(created),
                    "title": "",
                    "text": tw.get("text", ""),
                    "url": f"https://x.com/{username}/status/{tw['id']}",
                }
            )

    logger.info("X: %d件取得", len(items))
    return items


# ==========================================
# 5. Instagram（Apify: apify/instagram-scraper）
# ==========================================
def fetch_instagram(since_utc: datetime) -> list[dict[str, str]]:
    apify_token = os.getenv("APIFY_TOKEN")
    if not apify_token:
        logger.warning("APIFY_TOKEN 未設定のためInstagram取得をスキップします。")
        return []

    client = ApifyClient(apify_token)
    username = TARGET_CONFIG["instagram_username"]

    run_input = {
        "directUrls": [f"https://www.instagram.com/{username}/"],
        "resultsType": "posts",
        "resultsLimit": 5,
    }
    run = client.actor("apify/instagram-scraper").call(run_input=run_input)
    dataset_id = extract_dataset_id(run)
    if not dataset_id:
        logger.warning("Instagram: dataset IDが取得できませんでした。")
        return []

    items: list[dict[str, str]] = []
    for post in client.dataset(dataset_id).iterate_items():
        published = parse_dt_utc(post.get("timestamp"))
        if published and published >= since_utc:
            post_type = post.get("type", "Post")
            items.append(
                {
                    "source": f"Instagram({post_type})",
                    "published_jst": fmt_jst(published),
                    "title": "",
                    "text": (post.get("caption") or "")[:300],
                    "url": post.get("url") or f"https://www.instagram.com/{username}/",
                }
            )

    logger.info("Instagram: %d件取得", len(items))
    return items


# ==========================================
# 6. TikTok（Apify: clockworks/tiktok-profile-scraper）
# ==========================================
def fetch_tiktok(since_utc: datetime) -> list[dict[str, str]]:
    apify_token = os.getenv("APIFY_TOKEN")
    if not apify_token:
        logger.warning("APIFY_TOKEN 未設定のためTikTok取得をスキップします。")
        return []

    client = ApifyClient(apify_token)
    username = TARGET_CONFIG["tiktok_username"]

    run_input = {
        "profiles": [username],
        "resultsPerPage": 5,
        "shouldDownloadVideos": False,
        "shouldDownloadCovers": False,
        "shouldDownloadSubtitles": False,
        "shouldDownloadSlideshowImages": False,
    }
    run = client.actor("clockworks/tiktok-profile-scraper").call(run_input=run_input)
    dataset_id = extract_dataset_id(run)
    if not dataset_id:
        logger.warning("TikTok: dataset IDが取得できませんでした。")
        return []

    items: list[dict[str, str]] = []
    for post in client.dataset(dataset_id).iterate_items():
        published = parse_dt_utc(post.get("createTimeISO") or post.get("createTime"))
        if published and published >= since_utc:
            items.append(
                {
                    "source": "TikTok",
                    "published_jst": fmt_jst(published),
                    "title": "",
                    "text": (post.get("text") or "")[:300],
                    "url": post.get("webVideoUrl") or f"https://www.tiktok.com/@{username}",
                }
            )

    logger.info("TikTok: %d件取得", len(items))
    return items

# ==========================================
# 7. Geminiによるノイズ除去・重複統合・整形
# ==========================================
def summarize_with_gemini(
    items: list[dict[str, str]],
    failed_sources: list[str],
    now_jst: datetime,
) -> str | None:
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    system_instruction = f"""
あなたはタレント「{TARGET_CONFIG['name']}」の専属情報キュレーターです。
直近{LOOKBACK_HOURS}時間に収集されたJSONデータを整理し、LINEで読みやすい日次ダイジェストを作成してください。

# 厳守ルール
1. ノイズ除去: ネットニュースやWeb検索結果の中に「ゼロイチファミリア所属のタレント・まるぴ」以外の同名人物・店舗・別トピック、あるいは直近{LOOKBACK_HOURS}時間より明らかに古い記事や単なるプロフィールページが混ざっている場合は完全に除外すること。
2. 重複統合: 「Googleニュース」と「Gemini Web検索」で同じ話題・記事が重複している場合は1件にまとめ、最も分かりやすい要点と代表的なURL（実記事URLを優先）を1つだけ残すこと。また、すでにSNSセクションにある投稿と全く同じ内容のWeb検索結果も重複掲載しないこと。
3. フォーマット: LINEはMarkdown非対応のため、`**` や `#` や `[テキスト](URL)` は使わず、絵文字・記号とそのままタップできる生URLで整理すること。
4. 出力構成:
   - 先頭に日付ヘッダー（例: 📅 {now_jst.strftime('%Y/%m/%d')} まるぴ更新まとめ）
   - 「📱 SNS・YouTube更新」セクション（媒体名・時刻・1行要約・URL）
   - 「📰 ネット記事・出演・イベント情報」セクション（媒体名・記事要点・URL）
   - 更新がないセクションは省略してよい
5. ハルシネーション禁止: 入力JSON（およびGemini Web検索の参照元URL一覧）に含まれない情報やURLを絶対に創作しないこと。
6. 重要: ノイズ除去の結果、本人の更新も関連ニュースも【完全に0件】になった場合のみ、本文の代わりに `NO_RELEVANT_UPDATES` とだけ出力すること。
"""

    prompt = (
        f"現在時刻(JST): {now_jst.strftime('%Y-%m-%d %H:%M')}\n"
        f"収集データ(JSON):\n{json.dumps(items, ensure_ascii=False, indent=2)}"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    text = (response.text or "").strip()

    if text == "NO_RELEVANT_UPDATES" or not text:
        return None

    if failed_sources:
        text += f"\n\n⚠️ 一部取得失敗: {', '.join(failed_sources)}"

    text += f"\n\n👀 IGストーリーズ確認\nhttps://www.instagram.com/{TARGET_CONFIG['instagram_username']}/"
    return text


# ==========================================
# 8. LINE Messaging API 送信（Push）
# ==========================================
def send_line_push(message: str) -> None:
    token = os.environ["LINE_CHANNEL_ACCESS_TOKEN"]
    user_id = os.environ["LINE_USER_ID"]

    chunk_size = 4500
    chunks = [message[i : i + chunk_size] for i in range(0, len(message), chunk_size)][:5]

    payload = {
        "to": user_id,
        "messages": [{"type": "text", "text": chunk} for chunk in chunks],
    }
    res = requests.post(
        "https://api.line.me/v2/bot/message/push",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=20,
    )
    if not res.ok:
        logger.error("LINE送信エラー: %s %s", res.status_code, res.text)
        res.raise_for_status()
    logger.info("LINE送信完了（%d通）", len(chunks))


# ==========================================
# メイン処理
# ==========================================
def main() -> None:
    now_utc = datetime.now(timezone.utc)
    now_jst = now_utc.astimezone(JST)
    since_utc = now_utc - timedelta(hours=LOOKBACK_HOURS)

    logger.info("収集対象期間: %s 〜 %s (JST)", fmt_jst(since_utc), fmt_jst(now_jst))

    fetchers = [
        ("YouTube", fetch_youtube),
        ("Googleニュース", fetch_google_news),
        ("Gemini Web検索", fetch_gemini_web_search),
        ("X", fetch_x),
        ("Instagram", fetch_instagram),
        ("TikTok", fetch_tiktok),
    ]

    all_items: list[dict[str, str]] = []
    failed_sources: list[str] = []

    for name, func in fetchers:
        try:
            all_items.extend(func(since_utc))
        except Exception as e:
            logger.exception("%s の取得中にエラー発生: %s", name, e)
            failed_sources.append(name)

    if not all_items:
        logger.info("直近%d時間の更新は0件でした。", LOOKBACK_HOURS)
        if SEND_IF_EMPTY:
            empty_msg = f"📅 {now_jst.strftime('%Y/%m/%d')} まるぴ更新まとめ\n\n直近{LOOKBACK_HOURS}時間の更新・関連ニュースはありませんでした。"
            if failed_sources:
                empty_msg += f"\n\n⚠️ 一部取得失敗: {', '.join(failed_sources)}"
            send_line_push(empty_msg)
        return

    digest = summarize_with_gemini(all_items, failed_sources, now_jst)

    if not digest:
        logger.info("ノイズ除去後、関連更新は0件でした。")
        if SEND_IF_EMPTY:
            send_line_push(
                f"📅 {now_jst.strftime('%Y/%m/%d')} まるぴ更新まとめ\n\n直近{LOOKBACK_HOURS}時間の関連更新はありませんでした。"
            )
        return

    send_line_push(digest)


if __name__ == "__main__":
    main()
