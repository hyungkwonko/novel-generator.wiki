# [](#header-1)<span style="color:#088A08"> *Novel Writing in Korean by Articial Intelligence* </span>

<br><br>

## *Introduction* :information_source:
Artificial Intelligence(AI) is one of the most popular keywords nowadays in the machine learning society as well as the related industry. Among its applications, text generation utilizing deep network layers has received great attention [23, 24]. The most popular frameworks for handling phonic and textual data sets are Recursive Neural Networks (RNNs) and Long-Short Term Memory (LSTM) networks [7, 13, 21]. Since a novel has plot and flows of the stories, the information that was used in the beginning needs to be remembered and reused from time to time until the very last page for the natural context. From this perspective, RNNs is not appropriate to make logical connections between the previous and the following
sentence because of the vanishing gradient problem [3]. Instead, LSTM uses two different memory routes that can be trained to understand how the stories generally go on in given novel data from the combination of its long-term and short-term memory. Among many variants [4, 6], Bidirectional Long Short-Term Memory, which is an enhanced version of LSTM, is by far
one of the most popular. It is known to make successful results, especially when working with sequences of words and sentences, so-called natural language processing, which in turn have brought its wide usage in numerous current studies [5, 9].

An important practical aspect we have to care about is the unit of input data. In the task of novel generation, our view is that the choice of a right unit among possible unit candidates in training LSTM models enormously
aaffect the quality of the generated novel. Referring to the related works, possible choices for the unit of input data are individual words, n-grams, sentences and paragraphs [24, 25]. Indeed, a novel is made up of many scenes, and the scenes are a group of sentences. Likewise, sentences are a group of many morphemes. We decided to make sentence-to-sentence prediction models so as to avoid grammatical errors in single sentences. Furthermore, in terms of natural language understanding(NLU), the computer must pick up on each sentence so it can catch the pattern or flow how the novel goes on. Doc2Vec was used to vectorize all sentences in the text data into a set of numbers where morphemes were the basis for training.

Although there is a slight difference in the complexity of the model, most of the current approaches in text generation follow a single model scheme. But, no matter how long the model is trained or how complicated the model is, planting diverse ideas and dynamic plots is somewhat beyond its capacity when it comes to generating long storylines with limited provision. To stretch the story out toward another phase, we do not cherrypick the best one with maximum likelihood but select one among top-N candidates randomly in proportion to their probabilities. We make up the deficiency that still exists by introducing semi-automatic sentence selection with 5 independently designed models.

![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img2.png)

The dataset we used is a fan-fiction - a short story usually written by fans of boy groups in Korea such as DongBangShinKi or BigBang. The stories have plenty of characteristics in common with web-novels that are one of the most popular forms of short stories recently. For example, they consist of many dialogues, and the plot flows very quickly unlike traditional novels. Moreover, fan-fictions are easy to access and download since they are publicly and widely available free of charge in the online community. There is hardly any writer who is willing to reveal their own identity. Fan-fictions are, totally free from copyright, can be used without any permission because the writers never appear on the surface. To be more specific, all fan-fictions are personally written with great variation. Some contain inappropriate fake stories, for example, about a member of the boy group which might lead to legal trouble. We gathered approximately 300MB of fan-fiction data which is a sufficient amount of data to learn text patterns and incurs an ample amount of preprocessing time.

Using the motivations and datasets, we built 5 different LSTM-based AI models. Each of the models has its own meaning ranging from short-term plots to mid and long-term plots. We trained each model to recommend the next sentence. We let a person choose one sentence among what the AI models offer and then repeated the same process for a specified number of times. Lastly, we concatenated the sentences to compose the scene, connecting the scenes and producing a novel.

<br><br>

## *Related works* :information_source:
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img3.png)

As the topmost companies like Google, PayPal, and Netflix are creating values by adopting deep learning models, the powerful performance of deep learning is proven in numerous fields including text generation. With the growth of the AI industry, many works of AI-based text generation that uses deep learning as a base architecture are announced these days. Nevertheless, the high level of human intervention all over the generating process is still the universal tendency we can
nd among the works.

The most well-known one is [26] that drew huge attention to the public passing the first screening of `The Nikkei Hoshi Shinichi Literary Award`. Though there are some negative properties to be pointed out. Firstly, the limitation of dialogue exists in that the conversational patterns are stuck in a few types, besides, the emotional interchange that people might expect from an ordinary novel does not appear as it contains many monologues. Finally and most importantly, as the professor who wrote this novel have admitted, there were too many human labors involved that it is hard to be deemed as pure work of AI [12]. On the same year, NYU AI researcher, R. Goodwin, wrote a script for a short lm as the work of AI-based text generation [27]. Moreover, he co-worked with a filmmaker, Oscar Sharp, and produced a real lm. Critics complimented on this work while acknowledging that it had somewhat an awkward and bizarre way of storytelling. Also, MIT added a record in this eld by introducing `Shelley' that writes horror stories on Twitter [28]. She was named after the mother of Frankenstein, M. Shelley and trained to write creepy stories. She is deep learning-based AI and the writing process is pretty much the same as the other AI-based text generators. She randomly picks a snippet of a text and writes stories using her artificial neural network. However, due to an incomplete training mechanism of online learning that learns from the crowd's feedback over time, she returns a better outcome when working with a human by taking turns.

What listed above are breakthroughs in the work of AI-based text generation. But in reality, as mentioned before, all of them are criticized because of the huge amount of human intervention during the generating process. Mass media companies overstate as if AI can write an intact novel by itself, yet there is plenty of room for improvement.

<br><br>

## *Long Short Term Memory* :information_source:
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img4.png)
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img5.png)
RNN is known for its bad performance when related information and the application of it is long in distance
because of the vanishing gradient problem [3]. LSTM was introduced in [8] to solve this long term dependency. It consists of four main gates - input gate, forget gate, update cell state and output gate - which work interactively to decide what information ought to be stored or erased. Bidirectional RNN was first proposed in [20] and then it was modified for the LSTM. It is trained using both past and future information whereas the Vanilla LSTM only uses past information.

<br><br>

## *Word Embedding* :information_source:
The previous approach of word embedding includes one-hot encoding however this was not suitable to capture the similarities and differences among the training words as well as it spent a lot of space because of its sparse characteristic. As a new methodology, NNLM was proposed [2] in early 2000 but took too much time in the training session. Though a few years later, Word2Vec was able to solve this by introducing forward and backward propagation that makes the
model structure more simplified, which results in an outstanding performance [14]. Word2Vec is known to have two main advantages, memory efficiency and the ability to capture the relationships among the training words.

### Word2Vec
Word2Vec provides an efficient way for computing vector representation of words with CBoW and skip-gram method. CBoW is trained to predict the center word from the surroundings while skip-gram predicts surrounding words using the center one. Both of them are known for their good performance. But Skip-gram is more popular to researchers because CBoW requires more training time.

### Doc2Vec
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img6.png)
Doc2Vec was proposed a year after Word2Vec had become public [11]. Doc2Vec represents a paragraph to a set of vectors that makes the computer to get a grip on the meaning of each sentence. The paragraph vectors can be trained by two methods - distributed memory and distributed bag of words - and uniquely determined with the words in it. On the other hand, the
word vectors are shared through the entire dataset. For example, the word `apple' used at the first sentence has the same vector representation of that used in another sentence. In the model, the concatenation or average of word vectors is used to predict the next word. The paragraph vector represents the missing information from the present context and can work as an additional memory of the topic.
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img7.png)

<br><br>

## *Data Preprocessing* :information_source:
Data preprocessing is the most important work for the best outcome. The work we have done is divided into 3 main parts which are PoS tagging, minimizing the number of named entities and sentence tagging.

### PoS tagging
The biggest characteristic of Korean language is that it is an agglutinative language which requires to be analyzed
by its morphemes thoroughly so that the computer can catch the root meaning of each word in a sentence. It consists of 9 particles officially but this is not enough to scrutinize the details. The `Kkma` class in `KoNLPy` package helps to tag words with its part of speech with 56 small groups [16]. Some of the instances are NNP(proper noun), NP(pronoun), OL(foreign language) and so on. This work is important in two perspectives.

| Before PoS Tagging | After Pos Tagging |
|:---:|:---:|
| 사람은 | '사람/NNG', '은/JX' |
| 은목걸이 | '은/NNG', '목걸이/NNG' |

Firstly, there are homonyms that have to be distinguished. We can tell from the given example that the computer is properly getting the homonym such as '은' can be interpreted as 조사(JX) or 보통명사(NNG). The second one is because of the characteristic of an agglutinative language which results in many derivatives of a single verb. PoS tagging can handle this problem pretty well by picking out the root word of derivatives.

| Before PoS Tagging | After Pos Tagging |
|:---:|:---:|
| 걷다가 | '걷/VV', '다가/ECD' |
| 걸어서 | '걷/VV', '어서/ECD' |
| 걸으니 | '걷/VV', '으니/ECD' |

### Minimizing the number of named entities
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img8.png)
The novel usually contains many characters, more than 10 is not a rare case even in short stories. However, named entities can dominate the sentence vector. They should be minimized as much as they could to avoid negative influence in training the models.

### Sentence tagging
Sentence tagging was inspired by [1]. According to the author, the scene - a basic unit of the novel - works as one of four chords of fiction [1]. The two major chords are action and reaction, while the two minor chords are setup and deepening. Action and reaction tend to dominate, with the minor chords dropping in. He also claims that concatenating scenes can simply finish writing a novel. What we have done is tuning his idea a little bit so the model can utilize it. We set our goal to generate a scene by stacking three types of sentences instead of building a novel with four chords of scenes. We sorted sentences out with 3 main tags - **major sentence(a)**, **dialogue(b)** and **minor sentence(c)** - and divided the second part, the dialogue, into **beginning(x)**, **middle(y)** and **end(z)**. In addition to that, since there are many interrogative sentences in the dialogue, another **tag(q)** was added to mark on.

| Tag | Meaning |
|:---:|:---:|
| a | Major sentence |
| c | Minor sentence |
| b x | Dialogue, Beginning |
| b y | Dialogue, Middle |
| b z | Dialogue, End |
| b x/y/z q | Dialogue, Interrogative sentence |

To explain each group in detail, the major sentence refers to a sentence that is crucially related to the main plot. If this sentence is removed from the novel, the story becomes really awkward and nonsensical. the minor sentence refers to a sentence that is opposite to the major sentence. Even though this sentence is not contained in the novel, it has no problem for readers to understand the content. But they are important because they work like a seasoning in the food which keeps the reader from being tired of following the main plot. In terms of Doc2Vec, each document vector is comprised of the vectorized set of PoS tagged words in a given sentence, including a sentence tag - that we have additionally
put - that can have an effect on making the document vector. Running with this processed data, the model is able to understand how the sentences proceed. Below is the example of sentence tagging.

![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img13.png)

>Before sentence tagging: 시끌시끌하던 예진이의 방쪽으로 슬쩍 고개를 돌려봤던 준호는 폭 한숨을 내쉬며 다시 영단어집으로 시선을 끌어내렸다. 하지만 저쪽방이 하도 소란스러워서 이내 책을 덮어버렸다. "아우 진짜 저게 누나만 아니었으면 확 그냥" "아니었음 어쩌려고 우리가 질게 뻔하잖아?" "하긴" 이 집의 맏딸이자 이 쌍둥이의 누나인 김전영 양은 키도 160이 채 안되고 전체적으로 몸이 작지만 특공무술 유단자이다.

>After sentence tagging: 시끌시끌하던 예진이의 방쪽으로 슬쩍 고개를 돌려봤던 준호는 폭 한숨을 내쉬며 다시 영단어집으로 시선을 끌어내렸다 a. 하지만 저쪽방이 하도 소란스러워서 이내 책을 덮어버렸다 a. 아우 진짜 저게 누나만 아니었으면 확 그냥 b x. 아니었음 어쩌려고 우리가 질게 뻔하잖아 b y q. 하긴 b z. 이 집의 맏딸이자 이 쌍둥이의 누나인 김전영 양은 키도 160이 채 안되고 전체적으로 몸이 작지만 특공무술 유단자이다 c.

![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img14.png)


<br><br>

## *Models* :information_source:

### Temperature function
Temperature function is mostly used to normalize values within the softmax function. As avoid overfitting was essential in predicting the next sentence, we implemented it inside the model and optimized the parameter empirically. The application of it can be summarized as the following order.
1. The BiLSTM model predicted a vector A.
2. Found top N vectors that are similar to the predicted vector using cosine similarity.
3. Normalized the cosine similarities to consider them as probabilities.
4. Adjusted the calculated probabilities using the temperature function. The gap between probabilities can shrink or expand.
5. Picked one vector randomly with the given probabilities.

### Human-based greedy search
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img9.png)
The term human-based greedy search has already been used by a former researcher, A. Rakotomamonjy, in his work of acoustic scene classification with CNN architecture [18]. The main difference to the usual greedy search is the human involvement in selecting the best one. We made 5 slightly different models using BiLSTM and Doc2Vec that recommends the most suitable next sentence from the previous sentence or sentences. When each of them spits out a recommending sentence, the human is forced to choose among 5 of them. This process is repeated for pre-set times.

### Model specification

#### Model 1
The first model is not different from the simple feedforward deep learning architecture. It only uses the previous sentence to predict the next one.

#### Model 2
The second model uses two previous sentences to predict the next one. Likewise, a total of 7 was picked and then one of them is finally picked with probabilities. Since the very first prediction cannot have the last two previous sentences, the first model is used at the first prediction.

#### Model 3
The third model uses all previous sentences to predict the next one. The other conditions are the same as the second model. The 3 models mentioned share the same document vectors for both training and prediction.
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img10.png)


#### Model 4 & Model 5
The fourth and fifth model has a distinct architecture while the three above share the same document vectors and model structure. The only difference between the fourth and fifth model is that the latter regarded the 3 concatenated sentences
as a basic unit instead of two.
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img11.png)
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img12.png)

<br><br>

## *Experiments* :information_source:

#### Generating procedure
The whole process of the experiment can be summed
up as below.
1. Went through sentence embedding.
2. Trained 5 models with embedded sentences.
3. Predicted next sentence from each of the models. The first sentence was picked randomly from the dataset.
4. Chose one among 5 recommended sentences. A scene was made by repeating this for user-given times.
5. A novel is finished by concatenating scenes.

#### Model architecture
Two BiLSTM layers were stacked, and the pooling layer was added on top of them. Parameters were chosen after many trials and tests but it was tough because the evaluation index to appreciate good novels was still absent. Mean squared error was used as a loss function instead of cross-entropy loss function since it was more suitable to capture the error between real vector and the predicted one. Lastly, Adam optimizer was used.
![](https://github.com/hyungkwonko/novel-generator/blob/master/img/img15.png)


#### Final output
The title of the novel, BanHangA, is named after one of the training dataset's titles meaning rebellious child. The samples are saved in the [repo](https://github.com/hyungkwonko/novel-generator/tree/master/sample). These are also submitted to the web novel platform, [Blice](https://www.blice.co.kr/web/homescreen/main.kt), and introduced to the readers as a novel written by artificial intelligence.

<br><br>

## *Conclusion and Future Work* :information_source:

The main drawback of AI written novels is that it does not have a big flow but a group of small streams. This is often a trend found in the latest web-novels but hard to be called as a flawless novel. Nevertheless, there are novels without plots. For example, the novelist D. Richardson wrote 'Pilgrimage' on 1915 using one of the famous writing technique nowadays, the stream of consciousness which proved that a novel can have a deviate format [10]. It was criticized not following the conventional writing style of that period but the assessment of her is quite opposite these days. Likewise,
a new genre of art can be created from somewhere that was not expected at the beginning. Last but not least, the index to evaluate good novels remains as future work. This would make computers to generate a novel with pure beauty.

<br><br>

## *References* :information_source:
[1] Bell, J. S., Write great fiction: plot and structure, Writer's Digest Books, pp.113-129 (2004)

[2] Bengio, Y. and Ducharme, R., Vincent, P. and Janvin, C.. A neural probabilistic language model. Journal of Machine Learning Research, 3:1137{1155 (2003)

[3] Bengio, Y., Frasconi, P., and Simard, P. The problem of learning long-term dependencies in recurrent networks. IEEE-ICNN93, San Francisco, CA, pp.1183-1188 (1993)

[4] Chung, J., Gulcehre, C., Cho, K. and Bengio Y., Empirical evaluation of gated recurrent neural networks on sequence modeling. arXiv preprint arXiv:1412.3555 (2014)

[5] Cui, Z., Ke, R., and Wang, Y., Deep bidirectional and unidirectional LSTM recurrent neural network for network-wide traffic speed prediction. arXiv preprint arXiv:1801.02143 (2018)

[6] Gre, K., Srivastava, R. K., Koutnikk, J., Steunebrink, B. R, and Schmidhuber, J. LSTM: A Search Space Odyssey. arXiv preprint arXiv:1503.04069 (2015)

[7] Graves, A. and Schmidhuber, J., Framewise phoneme classification with bidirectional LSTM networks, IEEE International Joint Conference on Neural Networks (IJCNN) (2005)

[8] Hochreiter, S. and Schmidhuber, J., Long short term memory, Neural Computation, Vol.9(8), pp.1735{1780 (1997)

[9] Huang, Z., Bidirectional LSTM-CRF models for sequence tagging, arXiv preprint arXiv:1508.01991 (2015)

[10] Kim, B., A Novel without a plot: Modernist readership and boredom in Dorothy Richardson`s Pilgrimage,
Feminist Studies in English Literature Vol.25(2) (2017)

[11] Le, Q. and Mikolov, T., Distributed representations of sentences and documents. International Conference on Machine Learning (2014)

[12] Lee, J., A study on creative writing by artificial intelligence and the destiny of the author, The Journal of Korean Fiction Research (2017)

[13] Liu, B., Fu, J., Kato, M. P., Yoshikawa, M., Beyond narrative description: generating poetry from images by multi-adversarial training, arXiv preprint arXiv:1804.08473 (2018)

[14] Mikolov, T., Chen, K., Corrado, G., and Dean, J.. Efficient estimation of word representations in vector space. arXiv preprint arXiv:1301.3781 (2013)

[15] Olah, C., Understanding LSTM networks. Retrieved from http://colah.github.io/posts/2015-08-Understanding-LSTMs/ (2015)

[16] Park, E. L., and Cho, S., KoNLPy: Korean natural language processing in Python (2014)

[17] Pascanu, R., Mikolov, T. and Bengio, Y., On the difficulty of training recurrent neural networks. arXiv preprint arXiv:1211.5063 (2012)

[18] Rakotomamonjy, A., DCASE 2017 - Task 1: Human-based greedy search of CNN architecture, detection, and classification of acoustic scenes and events (2017)

[19] Rong, X., word2vec Parameter Learning Explained, arXiv preprint arXiv:1411.2738 (2014)

[20] Schuster, M. and Paliwal, K. K., Bidirectional recurrent neural networks, IEEE Transactions on Signal Processing, Vol.45(11), pp.2673{2681 (1997)

[21] Yi, X., Li, R., and Sun, M., Generating chinese classical poems with RNN encoder-decoder. arXiv preprint arXiv:1604.01537 (2016)

[22] Zheng, C., Zhai, S. and Zhang, Z., A Deep Learning Approach for Expert Identication in Question Answering Communities, arXiv preprint arXiv:1711.05350 (2017)

[23] Li, J., Monroe, W., Ritter, A., Galley, M., Gao, J. and Jurafsky D., Deep reinforcement learning for dialogue generation. arXiv preprint arXiv:1606.01541 (2016)

[24] Young, T., Hazarika, D., Poria, S. and Cambria, E., Recent Trends in Deep Learning-Based Natural Language Processing. arXiv preprint arXiv:1708.02709 (2017)

[25] Lebret, R., Grangier, D. and Auli, M.. Neural text generation from structured data with application to the biography domain. arXiv preprint arXiv:1603.07771 (2016)

[26] 有嶺雷太, コンピュータが小説を書く日, 名古屋大学大学院工学研究科佐藤 松崎研究室 (2016)

[27] Benjamin, Sunspring Final, Retrieved December 24, 2018, from https://www.docdroid.net/lCZ2fPA/sunspring-nal.pdf (2016)

[28] Shelley, Look Away, Retrieved December 24, 2018, from http://stories.shelley.ai/lookaway/ (2017)