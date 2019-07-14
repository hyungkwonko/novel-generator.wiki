Novel Writing in Korean[later check] by Articial Intelligence

1. Introduction
Articial Intelligence (AI) is one of the most popular
key words nowadays in the machine learning society
as well as the related industry. Among its applications,
text generation utilizing deep network layers
has received great attention [23, 24]. The most
popular frameworks for handling phonic and textual
data sets are Recursive Neural Networks (RNNs) and
Long-Short Term Memory (LSTM) networks [7, 13,
21]. Since a novel has plot and 
ows of the stories,
the information that was used in the beginning needs
Proceedings of the 30 th International Conference on Ma-
chine Learning, Atlanta, Georgia, USA, 2013. JMLR:
W&CP volume 28. Copyright 2013 by the author(s).
to be remembered and reused from time to time until
the very last page for the natural context. From this
perspective, RNNs is not appropriate to make logical
connections between the previous and the following
sentence because of the vanishing gradient problem [3].
Instead LSTM uses two dierent memory routes that
can be trained to understand how the stories generally
go on in given novel data from the combination of
its long-term and short-term memory. Among many
variants [4, 6], Bidirectional Long Short-Term Memory,
which is an enhanced version of LSTM, is by far
one of the most popular. It is known to make successful
results especially when working with sequences of
words and sentences, so called natural language processing,
which in turn have brought its wide usage in
numerous current studies [5, 9].
An important practical aspect we have to care about is
the unit of input data. In the task of novel generation,
our view is that the choice of a right unit among possible
unit candidates in training LSTM models enormously
aect the quality of generated novel. Referring
to the related works, possible choices for the unit of
input data are individual words, n-grams, sentences
and paragraphs [24, 25]. Indeed, a novel is made up of
many scenes, and the scenes are a group of sentences.
Likewise sentences are a group of many morphemes.
We decided to make sentence-to-sentence prediction
models so as to avoid grammatical errors in single sentences.
Furthermore, in terms of natural language understanding(
NLU), the computer must pick up on each
sentence so it can catch the pattern or 
ow how the
novel goes on. Doc2Vec was used to vectorize all sentences
in the text data into a set of numbers where
morphemes were the basis for training.
Although there is a slight dierence in the complexity
of the model, most of the current approaches in
text generation follow a single model scheme. But, no
mattere how long the model is trained or how complicated
the model is, planting diverse ideas and dynamic
plots is somewhat beyond its capacity when it comes
to generating long storylines with limited provision.
To stretch the story out toward another phase, we do

not cherrypick the best one with maximum likelihood
but select one among top-N candidates randomly in
proportion to their probabilities. We make up the de-
ciency that still exists by introducing semi-automatic
sentence selection with 5 independently designed models.
The dataset we used is a fan-ction - a short story
usually written[] by fans of boy groups in Korea such
as DongBangShinKi or BigBang. The stories have
plenty[] of characteristics in common with web-novels
that are one of the most popular forms of short stories
recently. For example, they consist of many dialogues,
and the plot 
ows very quickly unlike traditional novels.
Moreover, fan-ctions are easy to access and download
since they are publicly and widely available free of
charge []in the online community. There is hardly any
writer who is willing to reveal their own identity, and
fan-ctions are, totally free from copyright, used without
any permission because the writers never appear
on the surface. To be more specic, all fan-ctions are
personally written with great variation. Some contain
inappropriate fake stories, for example, about a member
of the boy group which might lead to legal trouble.
We gathered approximately 300MB of fan-ction
data which is an sucient amount of data to learn text
patterns and incurs an ample amount of preprocessing
time.
[]Using the motivations and datasets, we built 5 dierent
LSTM-based AI models. Each of the models has
its own meaning ranging from short-term plots to midand
long-term plots. We trained each model to recommend
the next sentence. We let a person choose one
sentence among what the AI models oer and then
repeated the same process for a specied number of
times. Lastly we concatenated the sentences to compose
the scene, connecting the scenes and producing a
novel.
2. Related works
As the top most companies like Google, PayPal, and
Net
ix are creating values by adopting deep learning
models, the powerful performance of deep learning is
proven in numerous elds including text generation.
With the growth of AI industry, many works of AIbased
text generation that uses deep learning as a base
architecture are announced these days. Nevertheless
the high level of human intervention all over the generating
process is still the universal tendency we can
nd among the works.
The most well-known one is [26] [later check] that
drew a huge attention to the public by passing the
rst screening of `The Nikkei Hoshi Shinichi Literary
Award`.[ HyungKwon reply: the word screening is used
here to say that it passed the rst assessment of the
novel writing competition, $ õ¨X 1( ì¬|
µüX􀀀ä Xø\ ¬©X􀀀µÈä. tÁXäà Ý
Üt ´ 8¥D äx Ý<\ ¸ ñ äx )
D Ýt ô µÈä. ] Though there are some negative
properties to be pointed out. Firstly, the limitation
of dialogue exists in that the conversational
patterns are stuck in a few types, besides, the emotional
interchange that people might expect from an
ordinary novel does not appear as it contains many
monologues. Finally and most importantly, as the professor
who wrote this novel have admitted, there were
too many human labors involved that it is hard to be
deemed as pure work of AI [12]. On the same year,
NYU AI researcher, R. Goodwin, wrote a script for
a short lm as the work of AI-based text generation
[27].[later check] Moreover he co-worked with a lmmaker,
Oscar Sharp, and produced a real lm. Critics
complimented on this work, while acknowledging that
it had somewhat an awkward and bizarre way of storytelling.
Also, MIT added a record in this eld by introducing
`Shelley' that writes horror stories on Twitter
[28].[later check] She was named after the mother of
Frankenstein, M. Shelley and trained to write creepy
stories. She is a deep learning based AI and the writing
process is pretty much the same as the other AI-based
text generators. She randomly picks a snippet of a text
and writes stories using her articial neural network.
However, due to an incomplete training mechanism of
online learning that learns from crowd's feedback over
time, she returns a better outcome when working with
human by taking turns.
What listed above are breakthroughs in the work of
AI-based text generation. But in reality, as mentioned
before, all of them are criticized because of the huge
amount of human intervention during the generating
process. Mass media companies overstate as if AI can
write an intact novel by itself, however there is a plenty
of room for improvement.
3. Long Short Term Memory
RNN is known for its bad performance when related
information and the application of it is long in distance
because of the vanishing gradient problem [3].
LSTM was introduced in [8] to solve this long term
dependency. It consists of four main gates - input
gate(it), forget gate(ft), update cell state(Ct) and output
gate(ot) - which work interactively to decide what
information ought to be stored or erased.

Forward Pass: The detailed computation of forward
pass is given by,
ft = (Wf  [ht􀀀1; xt] + bf ) (1)
it = (Wi  [ht􀀀1; xt] + bi) (2)
C~t = tanh(Wc  [ht􀀀1; xt] + bC) (3)
Ct = ft  Ct􀀀1 + it  C~t (4)
ot = (Wo  [ht􀀀1; xt] + bo) (5)
ht = ot  tanh(Ct) (6)
where bt and Wt mean the bias and weight matrix
on gate t when xt is the input and ht is the hidden
vector. The logistic sigmoid function and hyperbolic
tangent function are used as an activation function
and noted as  and tanh.
Backpropagation Through Time(BPTT): The
weights of the model is tuned meticulously as the training
goes back and forth while tting into given problem.
The BPTT of LSTM is computed by,
ht = t + ht (7)
Ct = ht  ht  (1 􀀀 tanh2(Ct)) + ht+1  ft􀀀1
(8)
C~t = Ct  it  (1 􀀀 C~t
2
) (9)
it = Ct  C~t  it  (1 􀀀 it) (10)
ft = Ct  Ct􀀀1  ft  (1 􀀀 ft) (11)
ot = ht  tanh(Ct􀀀1)  ot  (1 􀀀 ot) (12)
xt = WT  gatest (13)
ht􀀀1 = UT  gatest: (14)
With these calculations, the computation for the update
of each weight matrix is given by,
W =
XT
t=0
gatest 
 xt (15)
U =
XT
t=0
gatest+1 
 ht (16)
b =
XT
t=0
gatest+1 (17)
where t is the output dierence by the other layers,
ht is the output dierence by the next time step of
LSTM, W is the weight matrix of hidden state(h), and
U is the weight matrix of input(x).
Figure 2. Bidirectional LSTM architecture
Bidirectional LSTM: Bidirectional RNN was rst
proposed in [20] and then it was modied for the
LSTM. It is trained using both past and future information
whereas the Vanila LSTM only uses past
information. It is known to yield better outcome when
it is properly used. With the xed constant n,
􀀀!h
t is calculated
using inputs in a forward sequence from T 􀀀n
time to T 􀀀1. On the other hand
 􀀀
ht is calculated using
the inputs in reverse order from T 􀀀 n time to T 􀀀 1.
Then the two of them are merged with the calculation
below,
yt = (
􀀀!h
t ;
 􀀀
ht) (18)
where  function is used to combine the two output
sequences. It can be chosen as any kind of function
by the person who build it. Usually a concatenating
function, average function, multiplication function and
summation function is used.
4. Word Embedding
The previous approach of word embedding includes
one-hot encoding however this was not suitable to capture
the similarities and dierences among the training
words as well as it spent a lot of space because