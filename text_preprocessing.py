
import re

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)

# Membuat stemmer Bahasa Indonesia
stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

# Mengambil daftar stopword Bahasa Indonesia
stopword_factory = StopWordRemoverFactory()
stopwords = set(stopword_factory.get_stop_words())

# Kata negasi penting untuk analisis sentimen.
# Kata-kata ini jangan dihapus karena dapat mengubah makna sentimen.
negation_words = {
    "tidak", "bukan", "belum", "jangan",
    "kurang", "tak", "ga", "gak",
    "nggak", "enggak"
}

stopwords = stopwords - negation_words


def preprocess_text(text):
    """
    Tahapan preprocessing:
    1. Case folding
    2. Cleaning
    3. Tokenisasi
    4. Stopword removal
    5. Stemming
    """

    # Memastikan input berupa string
    if not isinstance(text, str):
        text = ""

    # 1. Case Folding
    text = text.lower()

    # 2. Cleaning
    # Menghapus URL
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Menghapus HTML
    text = re.sub(r"<.*?>", " ", text)

    # Menghapus username atau mention
    text = re.sub(r"@\w+", " ", text)

    # Menghapus angka dan karakter khusus
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Menghapus spasi berlebihan
    text = re.sub(r"\s+", " ", text).strip()

    # 3. Tokenisasi
    tokens = text.split()

    # 4. Stopword Removal
    tokens = [
        word for word in tokens
        if word not in stopwords
    ]

    # 5. Stemming
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    # Menggabungkan kembali token menjadi teks
    return " ".join(tokens)


# Pengujian preprocessing
if __name__ == "__main__":

    contoh = (
        "APLIKASI CAPCUT BAGUS BANGET, "
        "TAPI TIDAK BISA EXPORT VIDEO 😭"
    )

    hasil = preprocess_text(contoh)

    print("Teks Asli:")
    print(contoh)

    print("\nHasil Preprocessing:")
    print(hasil)
