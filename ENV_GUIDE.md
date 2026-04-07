# ENV Guide

File này giải thích nhanh các biến quan trọng trong `.env`.

## Profile Gợi Ý

**1. Max Speed**

```env
RAG_RETRIEVAL_PRESET=fast
RAG_RERANKER_STRATEGY=heuristic
RAG_QUERY_RETRIEVAL_MODE=local_fast
RAG_VERIFICATION_POLICY=never
RAG_EASY_QUESTION_POLICY=extractive_first
RAG_MCQ_FAST_PATH=true
```

Khi dùng:
- test nhanh
- corpus lớn, nhiều câu
- chấp nhận giảm độ chắc chắn

**2. Balanced**

```env
RAG_RETRIEVAL_PRESET=fast
RAG_RERANKER_STRATEGY=heuristic
RAG_QUERY_RETRIEVAL_MODE=adaptive
RAG_VERIFICATION_POLICY=hard_only
RAG_EASY_QUESTION_POLICY=extractive_first
RAG_MCQ_FAST_PATH=true
```

Khi dùng:
- đi thi thật
- muốn câu easy chạy rất nhanh
- vẫn giữ answer + verify cho câu hard

**4. Fast MCQ**

```env
RAG_FAST_MCQ_MODE=true
RAG_MCQ_BATCH_SIZE=8
RAG_MCQ_QUERY_RETRIEVAL_MODE=adaptive
RAG_MCQ_FAST_POLICY=batch_provider
RAG_MCQ_LOCAL_ACCEPT_THRESHOLD=0.42
RAG_MCQ_MARGIN_THRESHOLD=0.12
RAG_MCQ_OUTPUT_FORMAT=text
RAG_MCQ_VERIFICATION_POLICY=ambiguous_only
RAG_MCQ_SPEED_MODE_V2=true
RAG_MCQ_PRIMARY_PROVIDER=openai
RAG_MCQ_FALLBACK_PROVIDERS=grok,deepseek
RAG_MCQ_MAX_BATCH_SPLITS=3
RAG_MCQ_FORCE_LOCAL_FOR_SHORT=true
RAG_MCQ_HARD_RATIO_CAP=0.4
```

Khi dùng:
- đề chủ yếu là trắc nghiệm
- muốn gộp nhiều câu MCQ vào một request answer
- vẫn cho local scoring chốt nhanh các câu rõ ràng

**5. Fast MCQ V2**

Profile này gom toàn bộ MCQ về một provider chính để batch to hơn thay vì bị chia nhỏ theo round-robin.

Khuyến nghị:
- `RAG_MCQ_PRIMARY_PROVIDER=openai`
- `RAG_MCQ_FALLBACK_PROVIDERS=grok,deepseek`
- `RAG_MCQ_FORCE_LOCAL_FOR_SHORT=true`
- `RAG_MCQ_HARD_RATIO_CAP=0.4`

Ý nghĩa:
- chỉ khoảng 40% MCQ mơ hồ nhất mới được đẩy lên hybrid retrieval
- các câu MCQ ngắn được ưu tiên local
- số batch request thật giảm vì không còn chia theo 3 provider chính ngay từ đầu

**3. Max Accuracy**

```env
RAG_RETRIEVAL_PRESET=high_accuracy
RAG_RERANKER_STRATEGY=provider
RAG_QUERY_RETRIEVAL_MODE=hybrid
RAG_VERIFICATION_POLICY=always
RAG_EASY_QUESTION_POLICY=provider
RAG_MCQ_FAST_PATH=false
```

Khi dùng:
- benchmark nhỏ
- tối ưu chất lượng hơn tốc độ

## Các Biến Quan Trọng

**`RAG_ANSWER_MODE`**

- `grounded`: ép model bám evidence, trả lời ngắn hơn
- `freeform`: cho phép diễn giải nhiều hơn

**`RAG_RETRIEVAL_PRESET`**

- `fast`: top-k nhỏ, ưu tiên tốc độ
- `balanced`: mức trung bình
- `high_accuracy`: top-k lớn hơn, chậm hơn

**`RAG_RERANKER_STRATEGY`**

- `heuristic`: rerank local, nhanh
- `provider`: rerank bằng model, chậm hơn

**`RAG_QUERY_RETRIEVAL_MODE`**

- `local_fast`: chỉ lexical local, không query embedding API
- `hybrid`: luôn lexical + dense
- `adaptive`: local trước, nếu câu hard mới nâng lên hybrid

**`RAG_VERIFICATION_POLICY`**

- `always`: verify mọi câu
- `hard_only`: chỉ verify câu hard hoặc câu đáng nghi
- `never`: bỏ verify hoàn toàn

**`RAG_EASY_QUESTION_POLICY`**

- `extractive_first`: câu easy cố lấy đáp án trực tiếp từ evidence
- `provider`: câu easy vẫn gọi model

**`RAG_MCQ_FAST_PATH`**

- `true`: câu trắc nghiệm easy có thể chọn đáp án trực tiếp từ evidence
- `false`: MCQ luôn gọi provider

**`RAG_FAST_MCQ_MODE`**

- `true`: bật pipeline trắc nghiệm nhanh theo batch
- `false`: MCQ vẫn đi pipeline hiện tại

Khi bật:
- câu MCQ được gom theo provider
- retrieval vẫn tách theo câu
- các câu rõ ràng chốt local
- các câu mơ hồ được gửi batch lên provider

**`RAG_MCQ_BATCH_SIZE`**

- số câu MCQ gộp trong một request provider
- giá trị thực dụng: `6` đến `10`

**`RAG_MCQ_QUERY_RETRIEVAL_MODE`**

- `local_fast`: retrieval local cho toàn bộ MCQ
- `adaptive`: local trước, chỉ câu hard mới dùng hybrid
- `hybrid`: mọi câu MCQ đều dùng hybrid

**`RAG_MCQ_FAST_POLICY`**

- `lexical_first`: ưu tiên chốt local, ít gọi provider nhất
- `batch_provider`: local cho câu rõ, batch provider cho câu mơ hồ
- `hybrid_gate`: gần giống `batch_provider`, nhưng thiên về gọi provider cho câu chưa chắc

Khuyến nghị hiện tại:
- `batch_provider`

**`RAG_MCQ_LOCAL_ACCEPT_THRESHOLD`**

- ngưỡng score để chấp nhận đáp án local

**`RAG_MCQ_MARGIN_THRESHOLD`**

- độ chênh giữa option tốt nhất và option thứ 2 để chốt local

Nếu muốn local quyết đoán hơn:
- giảm các ngưỡng này

Nếu muốn cẩn thận hơn:
- tăng các ngưỡng này

**`RAG_MCQ_OUTPUT_FORMAT`**

- `text`: xuất nguyên văn đáp án
- `label`: xuất `A/B/C/D`

**`RAG_MCQ_VERIFICATION_POLICY`**

- `never`: không verify MCQ fast mode
- `ambiguous_only`: chỉ verify câu batch/mơ hồ
- `always`: verify mọi câu MCQ

**`RAG_MCQ_SPEED_MODE_V2`**

- `true`: pin toàn bộ MCQ vào một provider chính
- `false`: MCQ vẫn chia theo round-robin hiện tại

**`RAG_MCQ_PRIMARY_PROVIDER`**

- provider chính để xử lý batch MCQ
- nên chọn model nhanh và ổn định nhất cho bài trắc nghiệm

**`RAG_MCQ_FALLBACK_PROVIDERS`**

- danh sách provider fallback cho MCQ
- ví dụ: `grok,deepseek`

**`RAG_MCQ_MAX_BATCH_SPLITS`**

- số lần tối đa một batch được phép bị chẻ nhỏ khi provider trả lỗi
- vượt ngưỡng này sẽ rơi xuống single-question fallback

**`RAG_MCQ_FORCE_LOCAL_FOR_SHORT`**

- `true`: câu MCQ ngắn bị ưu tiên local retrieval/local score
- `false`: vẫn theo rule difficulty thông thường

**`RAG_MCQ_HARD_RATIO_CAP`**

- giới hạn tỷ lệ MCQ được phép đi vào hybrid retrieval trong một đợt
- ví dụ `0.4` nghĩa là chỉ khoảng 40% câu mơ hồ nhất mới được phép nâng lên hybrid

## Metrics Mới Trong Summary

Khi chạy fast MCQ mode, summary giờ có thêm:

- `mcq_batched_question_count`
- `mcq_batch_request_count`
- `mcq_batch_split_count`
- `mcq_single_fallback_count`
- `mcq_local_answer_count`
- `mcq_hybrid_retrieval_count`
- `mcq_local_retrieval_count`
- `average_mcq_batch_size`
- `provider_fallback_count`
- `timing.retrieval_seconds`
- `timing.batch_answer_seconds`
- `timing.verify_seconds`
- `timing.fallback_seconds`

**`RAG_LONG_ANSWER_VERIFY`**

- `true`: câu dài vẫn verify trong mode `hard_only`
- `false`: có thể bỏ verify cho câu dài

**`RAG_QUERY_EMBED_CACHE`**

- `true`: cache embedding câu hỏi trong RAM cho một lần chạy
- `false`: lần nào cũng embed lại

## Concurrency

**`RAG_MAX_CONCURRENT_QUESTIONS`**

- Tổng số câu xử lý song song trong toàn hệ thống.

**`RAG_PROVIDER_<N>_MAX_CONCURRENCY`**

- Giới hạn song song riêng cho từng provider.
- Nên chỉnh theo tốc độ và rate limit thực tế.

Gợi ý:

```env
RAG_PROVIDER_1_MAX_CONCURRENCY=2
RAG_PROVIDER_2_MAX_CONCURRENCY=3
RAG_PROVIDER_3_MAX_CONCURRENCY=4
```

**`RAG_VERIFY_MAX_CONCURRENCY`**

- Giới hạn riêng cho verify API call.
- Nên nhỏ hơn answer concurrency để verify không làm nghẽn hệ thống.

## Chunking

**`RAG_CHUNKING_STRATEGY`**

- `word_window`
- `sentence_window`
- `paragraph_preserving`
- `heading_or_page_aware`
- `hierarchical`

Khuyến nghị:
- benchmark: `word_window`, `hierarchical`
- thi thật: `hierarchical`

## Embedding

**`RAG_EMBEDDING_STRATEGY`**

- `provider:openai`: ép embedding dùng OpenAI
- `provider`: dùng provider đầu tiên có embedding
- `local-ngram`: local embedding ổn định hơn, dùng word/bigram/char n-gram hashing
- `local-hash`: alias cũ, hiện được map sang `local-ngram`
- `auto`: tự chọn provider nếu có, không thì local

Khuyến nghị hiện tại:

```env
RAG_EMBEDDING_STRATEGY=local-ngram
```

## Thực Tế Khi Chạy

Nếu muốn tốc độ:
- giảm `RAG_TOP_K_*`
- dùng `heuristic`
- dùng `adaptive`
- dùng `hard_only`

Nếu muốn chắc hơn:
- tăng `RAG_TOP_K_*`
- dùng `provider` reranker
- dùng `hybrid`
- dùng `always`
