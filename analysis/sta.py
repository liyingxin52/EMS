import json


def calculate_ratio_from_jsonl(file_path):
    """
    从给定的jsonl文件中读取数据，对'mm'字段和'total'字段分别求和，然后计算两者相除的结果。
    """
    mm_sum = 0
    total_sum = 0
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line.strip())
            mm_sum += data.get('mm', 0)  # 使用get方法获取'mm'值，若不存在则默认为0
            total_sum += data.get('total', 0)  # 同理获取'total'值

    if total_sum == 0:
        raise ZeroDivisionError("除数（total的总和）不能为零，请检查数据。")

    avg = mm_sum / total_sum
    print(f'{mm_sum} / {total_sum}')
    print(f"{file_path}: {avg}")

    return mm_sum / total_sum


model_name = 'mistral'
file_path = f'./{model_name}_sta.jsonl'
calculate_ratio_from_jsonl(file_path)
