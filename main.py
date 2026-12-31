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

TARGET_CONFIG = {
    "name": "まるぴ（ゼロイチファミリア所属）",
    "youtube_channel_id": os.getenv("YOUTUBE_CHANNEL_ID", "UCqxBM_bCWuYIm13ZLN1eCBQ"),
    "x_username": os.getenv("X_USERNAME", "marupi_8989"),
    "x_user_id": os.getenv("X_USER_ID", ""), # 設定しておくと毎回ID解決のAPI消費を省ける
    "instagram_username": os.getenv("INSTAGRAM_USERNAME", "marupi_8989"),
    "tiktok_username": os.getenv("TIKTOK_USERNAME", "marupi_8989"),
    # ニュースは広めに拾い、後段のGeminiで同名の無関係記事を除外する
    "news_query": os.getenv("NEWS_QUERY", '"まるぴ" when:1d'),
}

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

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
# 3. X API v2（公式API・従量課金）
# ==========================================
def fetch_x(since_utc: datetime) -> list[dict[str, str]]:
    bearer_token = os.getenv("X_BEARER_TOKEN")
    if not bearer_token:
        logger.warning("X_BEARER_TOKEN 未設定のためX取得をスキップします。")
        return []

    headers = {"Authorization": f"Bearer {bearer_token}"}
    user_id = TARGET_CONFIG["x_user_id"]
    username = TARGET_CONFIG["x_username"]

    # ユーザーIDが未指定ならusernameから解決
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
# 4. Instagram（Apify: apify/instagram-scraper）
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
        "resultsLimit": 5, # コスト削減のため最新5件のみ取得
    }
    run = client.actor("apify/instagram-scraper").call(run_input=run_input)
    if not run:
        return []

    items: list[dict[str, str]] = []
    for post in client.dataset(run["defaultDatasetId"]).iterate_items():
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
# 5. TikTok（Apify: clockworks/tiktok-profile-scraper）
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
        "resultsPerPage": 5, # コスト削減のため最新5件のみ取得
        "shouldDownloadVideos": False,
        "shouldDownloadCovers": False,
        "shouldDownloadSubtitles": False,
        "shouldDownloadSlideshowImages": False,
    }
    run = client.actor("clockworks/tiktok-profile-scraper").call(run_input=run_input)
    if not run:
        return []

    items: list[dict[str, str]] = []
    for post in client.dataset(run["defaultDatasetId"]).iterate_items():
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
# 6. Geminiによるノイズ除去・重複統合・整形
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
1. ノイズ除去: ネットニュースの中に「ゼロイチファミリア所属のタレント・まるぴ」以外の同名人物・店舗・別トピックが混ざっている場合は完全に除外すること。
2. 重複統合: 同じ話題（同一プレスリリースの転載記事など）は1件にまとめ、代表的なURLを1つだけ残すこと。
3. フォーマット: LINEはMarkdown非対応のため、`**` や `#` や `[テキスト](URL)` は使わず、絵文字・記号とそのままタップできる生URLで整理すること。
4. 出力構成:
   - 先頭に日付ヘッダー（例: 📅 {now_jst.strftime('%Y/%m/%d')} まるぴ更新まとめ）
   - 「📱 SNS・YouTube更新」セクション（媒体名・時刻・1行要約・URL）
   - 「📰 ネット記事・ニュース」セクション（記事要点・URL）
   - 更新がないセクションは省略してよい
5. ハルシネーション禁止: 入力JSONに含まれない情報やURLを絶対に創作しないこと。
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

    # 取得失敗した媒体があれば末尾に小さく付記
    if failed_sources:
        text += f"\n\n⚠️ 一部取得失敗: {', '.join(failed_sources)}"

    # ストーリーズ確認用の固定リンクを末尾に追加
    text += f"\n\n👀 IGストーリーズ確認\nhttps://www.instagram.com/{TARGET_CONFIG['instagram_username']}/"
    return text


# ==========================================
# 7. LINE Messaging API 送信（Push）
# ==========================================
def send_line_push(message: str) -> None:
    token = os.environ["LINE_CHANNEL_ACCESS_TOKEN"]
    user_id = os.environ["LINE_USER_ID"]

    # LINEの1メッセージ上限は5,000文字。余裕を持って4,500文字で分割（最大5通）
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
        ("X", fetch_x),
        ("Instagram", fetch_instagram),
        ("TikTok", fetch_tiktok),
    ]

    all_items: list[dict[str, str]] = []
    failed_sources: list[str] = []

    # 1つの媒体が落ちても他の媒体の通知は止めない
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
