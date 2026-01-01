# Gerekli kütüphaneleri import edelim
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import os

# Grafiklerin kaydedileceği klasörü oluşturalım
if not os.path.exists('grafikler'):
    os.makedirs('grafikler')

# 1. VERİ YÜKLEME
print("=== 1. VERİ YÜKLEME ===")
# Titanic veri setini yükleme
df = sns.load_dataset("titanic")
# İlk 5 satırı görüntüleme
print("İlk 5 satır:")
print(df.head())
print("\n" + "="*50 + "\n")

# 2. VERİ TÜRLERİNİ İNCELEME
print("=== 2. VERİ TÜRLERİNİ İNCELEME ===")
# Veri tiplerini görüntüleme
print("Veri tipleri:")
print(df.dtypes)
print("\nVeri seti boyutu:", df.shape)

# Sayısal ve kategorik değişkenleri belirleme
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"\nSayısal değişkenler ({len(numeric_columns)}): {numeric_columns}")
print(f"Kategorik değişkenler ({len(categorical_columns)}): {categorical_columns}")
print("\n" + "="*50 + "\n")

# 3. EKSİK VERİLERİN TESPİTİ VE İŞLENMESİ
print("=== 3. EKSİK VERİLERİN TESPİTİ VE İŞLENMESİ ===")
# Eksik verileri kontrol etme
missing_before = df.isnull().sum()
print("Eksik veri sayıları:")
print(missing_before)

print("\nEksik veri yüzdeleri:")
missing_percentage = (df.isnull().sum() / len(df) * 100).round(2)
print(missing_percentage)

# Sayısal sütunlardaki eksik verileri doldurma
print("\n--- Sayısal Değişkenlerdeki Eksik Verileri Doldurma ---")
for column in numeric_columns:
    if df[column].isnull().sum() > 0:
        # Medyan ile doldurma (aykırı değerlere karşı daha dayanıklı)
        median_value = df[column].median()
        df[column] = df[column].fillna(median_value)
        print(f"{column}: {missing_before[column]} eksik veri medyan ({median_value}) ile dolduruldu")

# Kategorik sütunlardaki eksik verileri doldurma
print("\n--- Kategorik Değişkenlerdeki Eksik Verileri Doldurma ---")
for column in categorical_columns:
    if df[column].isnull().sum() > 0:
        # En sık görülen değerle (mode) doldurma
        mode_value = df[column].mode()[0]
        df[column] = df[column].fillna(mode_value)
        print(f"{column}: {missing_before[column]} eksik veri mod ({mode_value}) ile dolduruldu")

# Doldurma işleminden sonra eksik veri kontrolü
missing_after = df.isnull().sum().sum()
print(f"\nDoldurma sonrası toplam eksik veri: {missing_after}")
print("\n" + "="*50 + "\n")

# 4. ÖLÇEKLENDİRME (FEATURE SCALING)
print("=== 4. ÖLÇEKLENDİRME (FEATURE SCALING) ===")
# 'age' ve 'fare' sütunları üzerinde ölçeklendirme uygulayalım

# Orijinal değerleri korumak için kopya oluşturma
df_scaled = df.copy()

# Standardizasyon (Z-score) - Ortalama 0, Standart Sapma 1
scaler_standard = StandardScaler()
df_scaled['age_standardized'] = scaler_standard.fit_transform(df[['age']])
df_scaled['fare_standardized'] = scaler_standard.fit_transform(df[['fare']])

# Min-Max Normalizasyonu - Değerleri 0-1 aralığına getirme
scaler_minmax = MinMaxScaler()
df_scaled['age_minmax'] = scaler_minmax.fit_transform(df[['age']])
df_scaled['fare_minmax'] = scaler_minmax.fit_transform(df[['fare']])

print("Ölçeklendirme öncesi ve sonrası karşılaştırma (ilk 5 satır):")
comparison_df = df_scaled[['age', 'age_standardized', 'age_minmax',
                          'fare', 'fare_standardized', 'fare_minmax']].head()
print(comparison_df)

print(f"\nStandardizasyon sonrası 'age' istatistikleri:")
print(f"Ortalama: {df_scaled['age_standardized'].mean():.2f}, Standart Sapma: {df_scaled['age_standardized'].std():.2f}")

print(f"\nMin-Max sonrası 'fare' istatistikleri:")
print(f"Minimum: {df_scaled['fare_minmax'].min():.2f}, Maksimum: {df_scaled['fare_minmax'].max():.2f}")
print("\n" + "="*50 + "\n")

# 6. KATEGORİK DEĞİŞKENLERİN KODLANMASI
print("=== 6. KATEGORİK DEĞİŞKENLERİN KODLANMASI ===")
df_encoded = df.copy()

# Label Encoding örneği: 'sex' sütunu
print("--- Label Encoding Örneği ('sex' sütunu) ---")
label_encoder = LabelEncoder()
df_encoded['sex_encoded'] = label_encoder.fit_transform(df['sex'])
print("Label Encoding sonucu:")
print(f"Orijinal değerler: {df['sex'].unique()}")
print(f"Kodlanmış değerler: {df_encoded['sex_encoded'].unique()}")
print("İlk 10 satır karşılaştırması:")
print(df_encoded[['sex', 'sex_encoded']].head(10))

# One-Hot Encoding örneği: 'embarked' sütunu
print("\n--- One-Hot Encoding Örneği ('embarked' sütunu) ---")
one_hot_encoded = pd.get_dummies(df['embarked'], prefix='embarked')
df_encoded = pd.concat([df_encoded, one_hot_encoded], axis=1)
print("One-Hot Encoding sonucu:")
print(f"Orijinal değerler: {df['embarked'].unique()}")
print("One-Hot encoded sütunları:", one_hot_encoded.columns.tolist())
print("İlk 5 satır:")
print(df_encoded[['embarked', 'embarked_C', 'embarked_Q', 'embarked_S']].head())

print("\n" + "="*50 + "\n")

# 7. TEMEL GRAFİKLERLE VERİ GÖRSELLEŞTİRME
print("=== 7. TEMEL GRAFİKLERLE VERİ GÖRSELLEŞTİRME ===")
# Grafiklerin boyutunu ayarlama
plt.figure(figsize=(18, 12))

# 1. Histogram - Yaş dağılımı
plt.subplot(2, 3, 1)
plt.hist(df['age'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Yaş Dağılımı (Histogram)\n- Sürekli değişken dağılımını gösterir\n- Yaşın frekans dağılımını analiz eder')
plt.xlabel('Yaş')
plt.ylabel('Frekans')

# 2. Boxplot - Bilet ücretleri
plt.subplot(2, 3, 2)
plt.boxplot(df['fare'])
plt.title('Bilet Ücretleri (Boxplot)\n- Aykırı değerleri ve dağılımı gösterir\n- Medyan ve çeyreklikleri görselleştirir')
plt.ylabel('Ücret')

# 3. Scatter plot - Yaş vs Bilet Ücreti
plt.subplot(2, 3, 3)
scatter = plt.scatter(df['age'], df['fare'], alpha=0.6, c=df['survived'], cmap='viridis', s=50)
plt.colorbar(scatter, label='Hayatta Kaldı (1: Evet, 0: Hayır)')
plt.title('Yaş vs Bilet Ücreti (Scatter Plot)\n- İki değişken arası ilişkiyi gösterir\n- Renkler hayatta kalma durumunu temsil eder')
plt.xlabel('Yaş')
plt.ylabel('Bilet Ücreti')

# 4. Bar plot - Cinsiyete göre hayatta kalma
plt.subplot(2, 3, 4)
survival_by_sex = df.groupby('sex')['survived'].mean()
survival_by_sex.plot(kind='bar', color=['pink', 'lightblue'])
plt.title('Cinsiyete Göre Hayatta Kalma Oranı\n- Kategorik değişken analizi\n- Kadınların hayatta kalma oranı daha yüksek')
plt.xlabel('Cinsiyet')
plt.ylabel('Hayatta Kalma Oranı')
plt.xticks(rotation=0)

# 5. Pie chart - Yolcu sınıfları
plt.subplot(2, 3, 5)
class_distribution = df['class'].value_counts()
plt.pie(class_distribution.values, labels=class_distribution.index, autopct='%1.1f%%',
        colors=['gold', 'lightcoral', 'lightskyblue'])
plt.title('Yolcu Sınıfı Dağılımı\n- Kategorik dağılımı yüzdesel gösterir\n- Sınıfların oransal dağılımı')

# 6. Heatmap - Korelasyon matrisi
plt.subplot(2, 3, 6)
# Sadece sayısal sütunlar için korelasyon
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
im = plt.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45)
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.title('Korelasyon Matrisi (Heatmap)\n- Değişkenler arası ilişkileri gösterir\n- Kırmızı: pozitif, Mavi: negatif korelasyon')

plt.tight_layout()
plt.savefig('grafikler/tum_grafikler.png', dpi=300, bbox_inches='tight')
plt.show()

# Her grafiği ayrı ayrı kaydet
figures = []

# 1. Histogram
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.hist(df['age'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
ax1.set_title('Yaş Dağılımı - Histogram')
ax1.set_xlabel('Yaş')
ax1.set_ylabel('Frekans')
plt.savefig('grafikler/yas_dagilimi_histogram.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Boxplot
fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.boxplot(df['fare'])
ax2.set_title('Bilet Ücretleri - Boxplot')
ax2.set_ylabel('Ücret')
plt.savefig('grafikler/bilet_ucretleri_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Scatter plot
fig3, ax3 = plt.subplots(figsize=(10, 6))
scatter = ax3.scatter(df['age'], df['fare'], alpha=0.6, c=df['survived'], cmap='viridis', s=50)
plt.colorbar(scatter, ax=ax3, label='Hayatta Kaldı')
ax3.set_title('Yaş vs Bilet Ücreti - Scatter Plot')
ax3.set_xlabel('Yaş')
ax3.set_ylabel('Bilet Ücreti')
plt.savefig('grafikler/yas_vs_ucret_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Bar plot
fig4, ax4 = plt.subplots(figsize=(10, 6))
survival_by_sex = df.groupby('sex')['survived'].mean()
survival_by_sex.plot(kind='bar', color=['pink', 'lightblue'], ax=ax4)
ax4.set_title('Cinsiyete Göre Hayatta Kalma Oranı')
ax4.set_xlabel('Cinsiyet')
ax4.set_ylabel('Hayatta Kalma Oranı')
ax4.set_xticklabels(survival_by_sex.index, rotation=0)
plt.savefig('grafikler/cinsiyet_hayatta_kalma_bar.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Pie chart
fig5, ax5 = plt.subplots(figsize=(10, 6))
class_distribution = df['class'].value_counts()
ax5.pie(class_distribution.values, labels=class_distribution.index, autopct='%1.1f%%',
        colors=['gold', 'lightcoral', 'lightskyblue'])
ax5.set_title('Yolcu Sınıfı Dağılımı')
plt.savefig('grafikler/yolcu_sinifi_dagilimi_pie.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Heatmap
fig6, ax6 = plt.subplots(figsize=(12, 8))
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
im = ax6.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(im, ax=ax6)
ax6.set_xticks(range(len(correlation_matrix.columns)))
ax6.set_xticklabels(correlation_matrix.columns, rotation=45)
ax6.set_yticks(range(len(correlation_matrix.columns)))
ax6.set_yticklabels(correlation_matrix.columns)
ax6.set_title('Korelasyon Matrisi - Heatmap')
plt.savefig('grafikler/korelasyon_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Tüm grafikler 'grafikler' klasörüne kaydedildi!")

# SONUÇ DEĞERLENDİRME RAPORU
print("\n" + "="*80)
print("📊 VERİ ÖN İŞLEME SONUÇ DEĞERLENDİRME RAPORU")
print("="*80)

print("\n🔍 1. VERİ SETİ GENEL BİLGİLERİ")
print(f"   • Toplam gözlem sayısı: {df.shape[0]}")
print(f"   • Toplam değişken sayısı: {df.shape[1]}")
print(f"   • Sayısal değişkenler: {len(numeric_columns)}")
print(f"   • Kategorik değişkenler: {len(categorical_columns)}")

print("\n✅ 2. EKSİK VERİ ANALİZİ")
print(f"   • İşlem öncesi toplam eksik veri: {missing_before.sum()}")
print(f"   • İşlem sonrası toplam eksik veri: {missing_after}")
print(f"   • Temizlenen eksik veri oranı: %{((missing_before.sum() - missing_after) / missing_before.sum() * 100):.1f}")

print("\n📈 3. ÖLÇEKLENDİRME BAŞARISI")
print("   • Standardizasyon (Z-score):")
print(f"     - Age: Ortalama → {df_scaled['age_standardized'].mean():.3f}, Std → {df_scaled['age_standardized'].std():.3f}")
print(f"     - Fare: Ortalama → {df_scaled['fare_standardized'].mean():.3f}, Std → {df_scaled['fare_standardized'].std():.3f}")
print("   • Min-Max Normalizasyon:")
print(f"     - Age: Min → {df_scaled['age_minmax'].min():.3f}, Max → {df_scaled['age_minmax'].max():.3f}")
print(f"     - Fare: Min → {df_scaled['fare_minmax'].min():.3f}, Max → {df_scaled['fare_minmax'].max():.3f}")

print("\n🎯 4. KATEGORİK KODLAMA SONUÇLARI")
print("   • Label Encoding:")
print(f"     - Sex: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
print("   • One-Hot Encoding:")
print(f"     - Embarked: {one_hot_encoded.columns.tolist()}")

print("\n📊 5. GÖRSELLEŞTİRME ÇIKTILARI")
print("   • Oluşturulan grafikler:")
print("     1. Yaş Dağılımı - Histogram (sürekli değişken analizi)")
print("     2. Bilet Ücretleri - Boxplot (aykırı değer analizi)")
print("     3. Yaş vs Ücret - Scatter Plot (ilişki analizi)")
print("     4. Cinsiyet-Hayatta Kalma - Bar Plot (kategorik analiz)")
print("     5. Yolcu Sınıfı - Pie Chart (dağılım analizi)")
print("     6. Korelasyon Matrisi - Heatmap (değişken ilişkileri)")

print("\n🏆 6. MAKİNE ÖĞRENMESİ HAZIRLIK DURUMU")
print("   ✅ Eksik veri problemi çözüldü")
print("   ✅ Sayısal değişkenler ölçeklendi")
print("   ✅ Kategorik değişkenler kodlandı")
print("   ✅ Veri kalitesi iyileştirildi")
print("   ✅ Görsel analizler tamamlandı")

print("\n💡 7. ÖNERİLER VE SONRAKİ ADIMLAR")
print("   • Aykırı değer analizi yapılabilir")
print("   • Feature engineering ile yeni değişkenler oluşturulabilir")
print("   • Train-test split ile model eğitimi için hazırlık yapılabilir")
print("   • Farklı makine öğrenmesi algoritmaları denenebilir")

print(f"\n📁 Grafikler 'grafikler' klasörüne kaydedildi:")
print("   - tum_grafikler.png (tüm grafikler bir arada)")
print("   - yas_dagilimi_histogram.png")
print("   - bilet_ucretleri_boxplot.png")
print("   - yas_vs_ucret_scatter.png")
print("   - cinsiyet_hayatta_kalma_bar.png")
print("   - yolcu_sinifi_dagilimi_pie.png")
print("   - korelasyon_heatmap.png")

print("\n" + "="*80)
print("🎉 VERİ ÖN İŞLEME SÜRECİ BAŞARIYLA TAMAMLANDI!")
print("="*80)

# Ek bilgiler
print(f"\nSon veri seti boyutu: {df.shape}")
print(f"Toplam eksik veri: {df.isnull().sum().sum()}")
print(f"Sayısal sütun sayısı: {len(numeric_columns)}")
print(f"Kategorik sütun sayısı: {len(categorical_columns)}")