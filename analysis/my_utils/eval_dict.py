from ast import literal_eval
import pandas as pd

# 给定的字符串
# data_str = "{'hotpotqa': 30.45, '2wikimqa': 26.79, 'musique': 9.72, 'multifieldqa_en': 30.35, 'narrativeqa': 18.25, 'qasper': 17.33, 'qmsum': 20.07, 'triviaqa': 84.62, 'samsum': 36.89, 'trec': 56.0}"

# 将字符串转换为字典
# data_dict = literal_eval(data_str)

data_dicts = [
{'hotpotqa': 30.51, '2wikimqa': 22.66, 'musique': 10.95, 'multifieldqa_en': 38.2, 'narrativeqa': 15.82, 'qasper': 22.0, 'gov_report': 23.86, 'qmsum': 20.92, 'multi_news': 23.26, 'triviaqa': 79.52, 'samsum': 36.77, 'trec': 60.0, 'passage_retrieval_en': 11.0, 'passage_count': 0.0, 'lcc': 52.47, 'repobench-p': 49.57}
,{'hotpotqa': 31.3, '2wikimqa': 22.61, 'musique': 10.82, 'multifieldqa_en': 38.73, 'narrativeqa': 15.38, 'qasper': 22.48, 'gov_report': 24.13, 'qmsum': 21.06, 'multi_news': 23.42, 'triviaqa': 79.46, 'samsum': 36.26, 'trec': 60.5, 'passage_retrieval_en': 11.5, 'passage_count': 0.5, 'lcc': 53.03, 'repobench-p': 50.38}
,{'hotpotqa': 31.74, '2wikimqa': 22.92, 'musique': 10.99, 'multifieldqa_en': 38.92, 'narrativeqa': 14.94, 'qasper': 21.51, 'gov_report': 23.95, 'qmsum': 21.25, 'multi_news': 22.93, 'triviaqa': 79.64, 'samsum': 36.61, 'trec': 59.0, 'passage_retrieval_en': 11.5, 'passage_count': 0.5, 'lcc': 53.58, 'repobench-p': 49.92}
,{'hotpotqa': 31.91, '2wikimqa': 22.66, 'musique': 11.03, 'multifieldqa_en': 38.18, 'narrativeqa': 14.8, 'qasper': 21.05, 'gov_report': 23.99, 'qmsum': 20.94, 'multi_news': 22.74, 'triviaqa': 79.38, 'samsum': 36.03, 'trec': 59.5, 'passage_retrieval_en': 11.0, 'passage_count': 0.5, 'lcc': 53.33, 'repobench-p': 50.16}
,{'hotpotqa': 31.79, '2wikimqa': 22.74, 'musique': 11.41, 'multifieldqa_en': 38.99, 'narrativeqa': 15.36, 'qasper': 20.98, 'gov_report': 24.02, 'qmsum': 21.22, 'multi_news': 23.17, 'triviaqa': 79.31, 'samsum': 36.14, 'trec': 59.5, 'passage_retrieval_en': 11.0, 'passage_count': 0.5, 'lcc': 52.91, 'repobench-p': 50.55}

]

# 计算均值
for data_dict in data_dicts:
    total_sum = sum(data_dict.values())
    num_values = len(data_dict)
    mean_value = total_sum / num_values if num_values > 0 else 0

    print("均值是:", round(mean_value, 2))


df = pd.DataFrame(data_dicts)
df.to_excel("output.xlsx", index=False, header=True, engine='openpyxl')

# 计算均值
# for data_dict in data_dicts:
#     total_sum = sum(data_dict.values())
#     num_values = len(data_dict)
#     mean_value = total_sum / num_values if num_values > 0 else 0
#
#     print("均值是:", round(mean_value, 2))

