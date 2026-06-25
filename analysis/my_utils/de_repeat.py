import json

# 用于存储不重复的 JSON 对象
unique_json_objects = set()

# 打开 .jsonl 文件并读取数据
with open('your_file.jsonl', 'r') as file:
    for line in file:
        # 将每行的 JSON 字符串转换为 Python 字典
        json_obj = json.loads(line.strip())
        # 将 Python 字典转换回 JSON 字符串，并将其添加到集合中以去除重复项
        # 使用 json.dumps 的 sort_keys 参数确保键的顺序一致，以便相同内容的 JSON 对象生成相同的字符串
        unique_json_objects.add(json.dumps(json_obj, sort_keys=True))

# 将去重后的 JSON 对象写回到新的 .jsonl 文件
with open('unique_file.jsonl', 'w') as file:
    for json_str in unique_json_objects:
        file.write(json_str + '\n')