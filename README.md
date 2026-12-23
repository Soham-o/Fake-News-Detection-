# Fake News Detection

A text classifier that separates real from fake news articles, using TF-IDF features and logistic regression.

## Results

On a held-out 20% test set (7,730 articles):

| Class | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| Fake | 0.99 | 0.98 | 0.98 |
| Real | 0.98 | 0.99 | 0.98 |

**Accuracy: 98.3%.** Read this alongside the limitations below.

## Approach

1. **Load** the real and fake article files, label them, and remove duplicate texts so the same article can't be in both train and test.
2. **Clean** the text. Real articles in this dataset often start with a "(Reuters)" tag, which would give the answer away, so everything up to it is removed.
3. **Vectorise** with TF-IDF (single words and pairs, 5,000 features).
4. **Classify** with logistic regression, on a stratified 80/20 split.

## Run it

```bash
git clone https://github.com/Soham-o/Fake-News-Detection-.git
cd Fake-News-Detection-
pip install -r requirements.txt
```

Download `True.csv` and `Fake.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) into this folder, then:

```bash
jupyter notebook main.ipynb
```

The last cell lets you paste in an article and classify it.

## Limitations

- The model learns writing style from one dataset. It does not check facts.
- Expect lower accuracy on other publishers, topics or time periods; that hasn't been measured.
