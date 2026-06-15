import os
import json
import jieba
from jieba import analyse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 停用詞表
stopwords = set(["的", "是", "了", "我", "我們", "你", "妳", "他", "她", "它", "之", "乎", "者", "也"])

# 資料讀取
def read_json_files(directory):
    data = []
    for file_name in os.listdir(directory):
        if file_name.endswith(".json"):
            file_path = os.path.join(directory, file_name)
            with open(file_path, 'r', encoding='utf-8') as file:
                file_data = json.load(file)
                data.append({"file_name": file_name, "content": file_data})
    return data

# 資料前處理
def preprocess_text(text):
    # 分詞
    tokens = jieba.lcut(text)
    # 去除停用詞
    tokens = [word for word in tokens if word not in stopwords]
    return tokens

# 查詢處理 - 基於 TF-IDF 和相關性擴展關鍵字
def expand_query(query, vectorizer, tfidf_matrix, corpus):
    expanded_query = set(query)
    query_vector = vectorizer.transform([" ".join(query)])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    ranked_indices = similarities.argsort()[-5:][::-1]  # 取最相關的 5 條記錄

    for idx in ranked_indices:
        related_terms = corpus[idx].split()
        expanded_query.update(related_terms)

    return list(expanded_query)

# 建立全文索引
def build_corpus(data):
    corpus = []
    document_map = []
    seen_contents = set()  # 用於去除重複資料

    for doc_id, document in enumerate(data):
        for date, articles in document["content"].items():
            for article_id, article in enumerate(articles):
                lines = article.split("\n")
                for line_id, line in enumerate(lines):
                    if line not in seen_contents:  # 如果尚未出現過
                        seen_contents.add(line)  # 加入已處理集合
                        corpus.append(" ".join(preprocess_text(line)))
                        document_map.append({
                            "file_name": document["file_name"],
                            "date": date,
                            "article_id": article_id,
                            "line_id": line_id,
                            "content": line
                        })
    return corpus, document_map

# TF-IDF 檢索
def tfidf_search(query_keywords, vectorizer, tfidf_matrix, document_map):
    query_vector = vectorizer.transform([" ".join(query_keywords)])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    ranked_results = sorted(enumerate(similarities), key=lambda x: -x[1])[:10]  # 取前 10 名
    results = []
    for i, score in ranked_results:
        if score > 0:  # 只返回相似度大於 0 的結果
            results.append({
                "file_name": document_map[i]["file_name"],
                "date": document_map[i]["date"],
                "article_id": document_map[i]["article_id"],
                "line_id": document_map[i]["line_id"],
                "content": document_map[i]["content"],
                "score": score
            })
    return results

# 標記關鍵字顏色
def highlight_keywords(text, keywords, original_query):
    for keyword in keywords:
        if keyword in original_query:  # 只標註原始查詢中的關鍵字
            text = text.replace(keyword, f"\033[91m{keyword}\033[0m")  # 使用 ANSI 顏色碼標紅
    return text

# 主程式
if __name__ == "__main__":
    # 假設 JSON 文件放在與程式相同的資料夾中
    data = read_json_files(".")
    print("資料已讀取完成，建立全文索引中...")

    # 建立全文索引與文檔映射
    corpus, document_map = build_corpus(data)
    vectorizer = TfidfVectorizer(tokenizer=lambda x: x.split())
    tfidf_matrix = vectorizer.fit_transform(corpus)
    print("全文索引建立完成！")

    # 用戶輸入查詢
    raw_query = input("請輸入您的搜尋需求，例如『AI 趨勢』：")
    query_keywords = preprocess_text(raw_query)
    expanded_query = expand_query(query_keywords, vectorizer, tfidf_matrix, corpus)  # 查詢擴展
    print(f"擴展後的查詢關鍵字：{expanded_query}")

    # 進行 TF-IDF 搜索
    search_results = tfidf_search(expanded_query, vectorizer, tfidf_matrix, document_map)

    # 格式化並輸出結果
    if search_results:
        print("搜尋結果：")
        for result in search_results:
            highlighted_content = highlight_keywords(result['content'], expanded_query, query_keywords)
            print(f"檔案: {result['file_name']} | 日期: {result['date']} | 文檔: {result['article_id']} | 第 {result['line_id'] + 1} 行 | 相似度: {result['score']:.4f}")
            print(f"內容: {highlighted_content}")
    else:
        print("未找到相關結果。")
