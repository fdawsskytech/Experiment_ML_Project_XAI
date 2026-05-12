import random
import os
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.datasets import fetch_20newsgroups
from sklearn import linear_model
from sklearn import tree
from sklearn import svm

"""تحميل وتجهيز مجموعات البيانات النصية المستخدمة في التجارب.

هذا الملف هو بوابة البيانات في المشروع:
- religion dataset (ملفات نصية محلية)
- 20newsgroups subsets
- multi-domain polarity dataset
"""

# مسار افتراضي لمجموعة multi-domain polarity إذا لم يحدد المستخدم مسارًا عبر متغيرات البيئة.
DEFAULT_POLARITY_PATH = os.path.join(os.path.dirname(__file__), 'multi_domain_polarity')
# يمكن تجاوز المسار الافتراضي عبر POLARITY_PATH.
POLARITY_PATH = os.environ.get('POLARITY_PATH', DEFAULT_POLARITY_PATH)
# مسار افتراضي لمجموعة religion المحلية داخل المشروع.
DEFAULT_RELIGION_PATH = os.path.join(os.path.dirname(__file__), 'religion_dataset')
# يمكن تجاوز المسار الافتراضي عبر RELIGION_PATH.
RELIGION_PATH = os.environ.get('RELIGION_PATH', DEFAULT_RELIGION_PATH)


def _load_religion_dataset(path_data):
  """تحميل dataset الدين من مجلدات atheism/christianity.

  الخطوات:
  1) قراءة كل الملفات النصية.
  2) خلط العينات داخل كل فئة.
  3) موازنة الفئتين بأخذ الحد الأدنى.
  4) تقسيم 80/20 إلى تدريب/اختبار.
  5) ترميز labels: christianity=1 و atheism=0.
  """
  random.seed(1)
  # نتوقع وجود مجلدين واضحين لكل فئة.
  atheism_dir = os.path.join(path_data, 'atheism')
  christianity_dir = os.path.join(path_data, 'christianity')
  if not os.path.isdir(atheism_dir) or not os.path.isdir(christianity_dir):
    raise ValueError('Religion dataset folder not found. Expected atheism/ and christianity/ under %s' % path_data)

  def read_dir(dir_path):
    # قراءة كل وثيقة كنص خام مع تجاهل أخطاء الترميز.
    docs = []
    for name in sorted(os.listdir(dir_path)):
      fpath = os.path.join(dir_path, name)
      if os.path.isfile(fpath):
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
          docs.append(f.read())
    return docs

  neg = read_dir(atheism_dir)
  pos = read_dir(christianity_dir)
  # خلط العينات ثم موازنة الفئتين لمنع الانحياز العددي.
  random.shuffle(pos)
  random.shuffle(neg)
  # نأخذ الحد الأدنى حتى تكون الفئتان متوازنتين بالكامل.
  limit = min(len(pos), len(neg))
  pos = pos[:limit]
  neg = neg[:limit]
  # تقسيم مستقل لكل فئة بنسبة 80/20.
  split_pos = int(len(pos) * 0.8)
  split_neg = int(len(neg) * 0.8)
  # دمج عينات التدريب من الفئتين في قائمة واحدة.
  train_data = pos[:split_pos] + neg[:split_neg]
  # دمج عينات الاختبار من الفئتين في قائمة واحدة.
  test_data = pos[split_pos:] + neg[split_neg:]
  # ترميز الفئات: المسيحية=1، الإلحاد=0.
  train_labels = [1] * len(pos[:split_pos]) + [0] * len(neg[:split_neg])
  test_labels = [1] * len(pos[split_pos:]) + [0] * len(neg[split_neg:])
  return train_data, np.array(train_labels), test_data, np.array(test_labels), ['atheism', 'christianity']


def LoadDataset(dataset_name):
  """واجهة موحدة لاختيار dataset حسب الاسم."""
  if dataset_name == 'religion':
    # تحميل نسخة البيانات المحلية المستخدمة في أغلب تجارب هذا المشروع.
    return _load_religion_dataset(RELIGION_PATH)
  if dataset_name.endswith('ng'):
    # اختيار subsets صغيرة من 20newsgroups حسب الاسم.
    if dataset_name == '2ng':
      cats = ['alt.atheism', 'soc.religion.christian']
      class_names = ['Atheism', 'Christianity']
    if dataset_name == 'talkng':
      cats = ['talk.politics.guns', 'talk.politics.misc']
      class_names = ['Guns', 'PoliticalMisc']
    if dataset_name == '3ng':
      cats = ['comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware', 'comp.windows.x']
      class_names = ['windows.misc', 'ibm.hardware', 'windows.x']
    # جلب split التدريب والاختبار مباشرة من sklearn datasets.
    newsgroups_train = fetch_20newsgroups(subset='train',categories=cats)
    newsgroups_test = fetch_20newsgroups(subset='test',categories=cats)
    train_data = newsgroups_train.data
    train_labels = newsgroups_train.target
    test_data = newsgroups_test.data
    test_labels = newsgroups_test.target
    return train_data, train_labels, test_data, test_labels, class_names
  if dataset_name.startswith('multi_polarity_'):
    # استخراج اسم المجال (books/dvd/kitchen/...) من اسم dataset.
    name = dataset_name.split('_')[2]
    return LoadMultiDomainDataset(os.path.join(POLARITY_PATH, name))


def LoadMultiDomainDataset(path_data, remove_bigrams=True):
  """تحميل multi-domain polarity وتحويل تمثيل feature:count إلى نص."""
  random.seed(1)
  pos = []
  neg = []
  def get_words(line, remove_bigrams=True):
    # تحويل سطر بصيغة token:count إلى كلمات مكررة بعدد count.
    z = [tuple(x.split(':')) for x in re.findall('\w*?:\d', line)]
    if remove_bigrams:
      z = ' '.join([' '.join([x[0]] * int(x[1])) for x in z if '_' not in x[0]])
    else:
      z = ' '.join([' '.join([x[0]] * int(x[1])) for x in z])
    return z
  # قراءة الملفين القياسيين للمجموعة: negative.review و positive.review.
  for line in open(os.path.join(path_data, 'negative.review')):
    neg.append(get_words(line, remove_bigrams))
  for line in open(os.path.join(path_data, 'positive.review')):
    pos.append(get_words(line, remove_bigrams))
  # خلط العينات قبل التقسيم لمنع تأثير ترتيب الملف الأصلي.
  random.shuffle(pos)
  random.shuffle(neg)
  # تقسيم 80/20 لكل فئة ثم الدمج.
  split_pos = int(len(pos) * .8)
  split_neg = int(len(neg) * .8)
  train_data = pos[:split_pos] + neg[:split_neg]
  test_data = pos[split_pos:] + neg[split_neg:]
  train_labels = [1] * len(pos[:split_pos]) + [0] * len(neg[:split_neg])
  test_labels = [1] * len(pos[split_pos:]) + [0] * len(neg[split_neg:])
  return train_data, np.array(train_labels), test_data, np.array(test_labels), ['neg', 'pos']
