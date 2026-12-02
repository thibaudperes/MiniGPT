# MiniGPT – Un petit GPT écrit à la main, de la lettre au tokenizer BPE

## Contexte

Les grands modèles de langage (LLM) écrivent du texte en devinant le morceau suivant, encore
et encore. Je voulais comprendre ce qu'il y a vraiment à l'intérieur.

J'ai donc écrit un petit GPT moi-même, pièce par pièce, avec PyTorch. Puis je l'ai entraîné
sur les pièces de Shakespeare, d'abord lettre par lettre, puis avec mon propre tokenizer.

Ma démarche s'appuie sur les cours d'Andrej Karpathy : « Let's build GPT » et son cours sur
le tokenizer. J'ai réécrit chaque étape moi-même, et j'ai vérifié chaque calcul sur de petits
exemples avant de passer à la suite.

## Objectif

Le modèle lit un morceau de texte et doit deviner le morceau suivant. Il apprend sur environ
1,1 million de caractères de Shakespeare.

Pour mesurer ses progrès, j'utilise la perte (la *cross-entropy*). Plus le modèle donne une
forte probabilité à la bonne réponse, plus la perte est faible. Un modèle qui répond au
hasard parmi N réponses possibles a une perte de ln(N).

Je garde 90 % du texte pour l'entraînement, et 10 % pour la validation. Le modèle ne voit
jamais la validation pendant l'apprentissage : c'est elle qui dit s'il a vraiment appris.

## Démarche

### 1. Du texte aux numéros : les tokens

Un réseau de neurones ne lit que des nombres. Je découpe donc le texte en petits morceaux,
les tokens, et je donne un numéro à chacun.

Je commence par le plus simple : un token par lettre. Sur le texte « bonjour bonsoir », le
vocabulaire compte 9 caractères. `stoi` donne un numéro à chaque caractère, et `itos` fait le
chemin inverse.

Sur Shakespeare, le vocabulaire compte 65 caractères : les lettres, la ponctuation, l'espace
et le retour à la ligne.

### 2. Des numéros aux vecteurs : les embeddings

Un numéro n'est qu'une étiquette : la lettre 8 ne vaut pas 8 fois la lettre 1. Chaque token
devient donc un vecteur de nombres, appris pendant l'entraînement. C'est l'embedding du token.

Ce vecteur ne dit rien de la place du token dans le texte. J'ajoute donc un second vecteur
appris, un par position. Le vecteur d'entrée est la somme des deux : il dit quelle lettre, et
où.

### 3. L'attention : chaque token regarde les tokens d'avant

Pour deviner la suite, un token doit savoir ce qui le précède. Un GPT a une règle : un token
ne regarde que les tokens d'avant, jamais ceux d'après. Sinon, il lirait la réponse.

Je construis l'attention en quatre temps :

1. Chaque token prend la moyenne de lui-même et de tous les tokens d'avant. Je la calcule
   d'abord avec une boucle.
2. Je refais la même moyenne avec un produit de matrices. Une matrice triangulaire
   (`torch.tril`) met des 0 sur le futur.
3. Chaque token produit trois vecteurs : une *query* (ce qu'il cherche), une *key* (ce qu'il
   est) et une *value* (ce qu'il transmet). Le score entre deux tokens est le produit de la
   query de l'un par la key de l'autre.
4. Le masque met −∞ sur le futur. Le softmax transforme les scores en poids qui somment à 1,
   et le futur reçoit un poids nul. La sortie est la moyenne pondérée des values.

La moyenne simple n'est qu'un cas particulier : celui où tous les scores sont égaux.

### 4. Les pièces du modèle

Je range chaque pièce dans une classe PyTorch :

| Classe | Rôle |
|---|---|
| `Head` | une tête d'attention : query, key, value, masque, softmax |
| `MultiHead` | plusieurs têtes en parallèle, collées côte à côte, puis combinées par `proj` |
| `FeedForward` | un petit réseau Linear → ReLU → Linear, où chaque token réfléchit seul |
| `Block` | LayerNorm, attention, LayerNorm, feed-forward, avec des connexions résiduelles |
| `MiniGPT` | les embeddings, les blocs empilés, une LayerNorm, puis un score par token |

L'attention fait communiquer les tokens. Le feed-forward les fait réfléchir. Les connexions
résiduelles (`x = x + ...`) ajoutent ce résultat au token, sans effacer ce qu'il était.

Mon modèle a des vecteurs de 64 nombres, 4 têtes et 4 blocs. Il lit 64 tokens d'un coup.

### 5. L'entraînement, lettre par lettre

À chaque itération, je tire 32 morceaux de 64 lettres au hasard. La bonne réponse est le même
morceau, décalé d'une lettre. Chaque morceau donne donc 64 exemples d'un coup.

J'entraîne le modèle pendant 3 000 itérations, avec l'optimiseur Adam. Toutes les 300, je
mesure la perte sur l'entraînement et sur la validation. Le modèle compte 211 777 paramètres.

Pour générer du texte, je pars d'un token, je tire le suivant selon les probabilités du
modèle, je l'ajoute, et je recommence.

### 6. Un tokenizer plus efficace : le BPE

Un token par lettre, c'est beaucoup de tokens pour un texte. Le modèle lit 64 lettres, soit
à peine une ligne.

Le BPE (*byte pair encoding*) regroupe les lettres qui vont souvent ensemble. Je cherche la
paire de tokens voisins la plus fréquente, et je la remplace par un nouveau token. Puis je
recommence.

- `compter_paires` compte chaque paire de tokens voisins.
- `fusionner` remplace une paire par un nouveau numéro.
- Je répète 500 fois : le vocabulaire passe de 65 à 565 tokens.
- `encoder` applique les fusions dans l'ordre où je les ai apprises, et `decoder` repasse au
  texte.

La toute première fusion est « e » suivi d'un espace. Viennent ensuite « th », puis des
morceaux de mots de plus en plus longs, comme « with ».

Le texte de Shakespeare passe de 1 115 394 lettres à 490 609 tokens. Un token tient donc en
moyenne 2,27 caractères. Avec les mêmes 64 tokens, le modèle lit maintenant environ
145 caractères.

### 7. Le même modèle, sur les tokens BPE

Je reprends exactement le même MiniGPT, avec les mêmes réglages et la même boucle
d'entraînement. Seule la taille du vocabulaire change : 565 au lieu de 65. Le modèle compte
276 277 paramètres.

## Résultats

Perte sur la validation, après 2 700 itérations (la dernière mesure) :

| Modèle | Tokens possibles | Hasard (ln N) | Entraînement | Validation |
|---|---:|---:|---:|---:|
| Par lettres | 65 | 4,17 | 1,611 | **1,808** |
| En BPE | 565 | 6,34 | 3,432 | **3,881** |

![Pertes d'entraînement et de validation](figures/pertes.png)

Les deux pertes ne se comparent pas directement. Elles ne mesurent pas la même chose. La
première mesure la difficulté de deviner une lettre parmi 65. La seconde mesure celle de
deviner un token parmi 565, et un token vaut en moyenne 2,27 lettres. Chaque modèle se
compare donc à son propre hasard : 4,17 pour les lettres, 6,34 pour le BPE.

En BPE, l'écart entre l'entraînement et la validation est plus grand. Le texte ne compte plus
que 441 548 tokens d'entraînement, pour un vocabulaire 9 fois plus grand.

Un extrait du texte généré par le modèle par lettres :

```
SICINIUS:
Heire way no goss par flastlesness reman,
Of you are in his in manishal;
You shall not castured leave of tique
```

Un extrait du texte généré par le modèle en BPE :

```
BRUTUS:
Is but mad; manchargal,
To curse wile dattle!
Which but, Come, take your sounter content and which.
```

Les deux modèles ont appris la forme d'une pièce : des noms de personnages en majuscules,
suivis de deux-points, puis des répliques. Beaucoup de mots existent, mais les phrases n'ont
pas de sens.

## Du MiniGPT à distilgpt2

distilgpt2 est un vrai modèle de langage, avec 82 millions de paramètres. Il a la même
architecture que mon MiniGPT, en plus grand : 6 blocs au lieu de 4, 12 têtes au lieu de 4,
des vecteurs de 768 nombres au lieu de 64, et 50 257 tokens au lieu de 565.

Chaque pièce de mon MiniGPT a son équivalent dans distilgpt2 :

| Mon MiniGPT | distilgpt2 |
|---|---|
| `tok_emb` | `wte` : Embedding(50 257, 768) |
| `pos_emb` | `wpe` : Embedding(1 024, 768) |
| mes `Block` | `h` : 6 blocs `GPT2Block` |
| `ln1`, `ln2` dans chaque bloc | `ln_1`, `ln_2` |
| `ln` après les blocs | `ln_f` |
| `query`, `key`, `value` de mes `Head` | `attn.c_attn` : les trois en une seule couche, 768 → 2 304 |
| `proj` de `MultiHead` | `attn.c_proj` : 768 → 768 |
| les deux `nn.Linear` de `FeedForward` | `mlp.c_fc` (768 → 3 072) et `mlp.c_proj` (3 072 → 768) |
| `head` (un score par token) | `lm_head` (50 257 scores), ou une tête de classification |
| mon BPE de 500 fusions | le tokenizer BPE de GPT-2, à 50 257 tokens |

Deux différences de détail : distilgpt2 utilise la fonction GELU au lieu de ReLU, et ajoute
du *dropout* pendant l'entraînement.

J'ai utilisé distilgpt2 dans mon projet
[Name That LLM](https://github.com/thibaudperes/Google_Name_That_Llm). J'y remplace la tête par une
sortie à 18 réponses, pour reconnaître quel LLM a écrit un texte. Avec LoRA, je n'entraîne
que de petites matrices ajoutées aux couches `c_attn`, `c_proj` et `c_fc` : celles qui
correspondent à mes query, key, value, à `proj` et au feed-forward.

## Le notebook

Toute la démarche est détaillée dans [`notebooks/minigpt.ipynb`](notebooks/minigpt.ipynb),
avec le code et les résultats de chaque étape. Il se lit directement sur GitHub, sans rien
installer.

## Limites

- Le modèle est minuscule : 211 777 paramètres par lettres et 276 277 en BPE, contre
  82 millions pour distilgpt2. Il imite la forme de Shakespeare, mais ses phrases n'ont pas
  de sens.
- L'entraînement est court : 3 000 itérations, moins de 2 minutes sur mon Mac M1. La perte
  de validation baissait encore à la fin.
- Mon BPE est écrit pour être lisible, pas rapide : les 500 fusions prennent près de
  2 minutes. Il ne connaît que les caractères de Shakespeare.
- Je ne mesure la perte que sur 20 batchs tirés au hasard. Les chiffres varient donc un peu
  d'une mesure à l'autre.
