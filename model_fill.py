def fill_mask(input_text,model,tokenizer):
    prompt_text = []
    t5_prompt = '<extra_id_0>'
    for text in input_text:
        prompt_text.append(text.replace('[MASK]', t5_prompt))
    # print(f'prompt_text: {prompt_text}')
    input_ids = tokenizer(prompt_text, return_tensors="pt",padding=True,truncation=True,max_length=512).input_ids.to('cuda')

    # 生成填补内容
    outputs = model.generate(
        input_ids, 
        max_length=128, 
        do_sample=True, 
        top_p=0.9, 
        temperature=1.0
    )
    
    res = []
    for output in outputs:
        decoded = tokenizer.decode(output, skip_special_tokens=False)
        # 更健壮的解析逻辑
        try:
            # T5 输出通常是: <pad> <extra_id_0> content <extra_id_1> ...
            if '<extra_id_0>' in decoded:
                content = decoded.split('<extra_id_0>')[1]
                if '<extra_id_1>' in content:
                    content = content.split('<extra_id_1>')[0]
                else:
                    content = content.split('</s>')[0]
                res.append(content.strip())
            else:
                # 兜底：如果没有找到 sentinel token，尝试直接去头去尾
                res.append(decoded.replace('<pad>', '').replace('</s>', '').strip())
        except Exception as e:
            print(f"解析出错: {decoded}, Error: {e}")
            res.append("") # 出错填空字符串

    filled_text = [text.replace('[MASK]', item) for item, text in zip(res, input_text)]
    fill_content = [item for item in res]
    return filled_text,fill_content