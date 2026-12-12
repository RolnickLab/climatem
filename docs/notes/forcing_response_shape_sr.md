# Oblik odgovora na CO2 i CH4: šta fiksira fizika, a šta model uči

Pola strane za poglavlje o metodi. Reference proverene na mreži 1. 12. 2026 (DOI dole); brojevi označeni sa
„(provereno)“ su pročitani iz radova, onaj sa „(proveri)“ nije.

## Zračno forsiranje raste sa logaritmom CO2

Višak energije koji CO2 zadržava u klimatskom sistemu, zračno forsiranje ΔF u W m⁻², raste sa logaritmom
koncentracije, a ne sa samom koncentracijom:

    ΔF_CO2 = 5.35 · ln(C / C₀)        (Myhre i sar., 1998, Geophys. Res. Lett. 25(14), 2715–2718, doi:10.1029/98GL01908; provereno)

gde je C koncentracija CO2, a C₀ referentna, predindustrijska vrednost od oko 280 ppm. Svako dupliranje dodaje
isto forsiranje, 5.35 · ln 2 ≈ 3.7 W m⁻²: i 280 → 560 ppm i 560 → 1120 ppm dodaju po 3.7 W m⁻². Etminan i sar.
(2016, Geophys. Res. Lett. 43(24), 12614–12623, doi:10.1002/2016GL071930; provereno) su formulu popravili za
preklapanje sa N2O i za visoke koncentracije; IPCC AR6, prvi deo, poglavlje 7 (Forster i sar., 2021, i dodatna
tabela 7.SM.1, važi za 180–2000 ppm CO2) koristi Etminanov oblik i daje 3.93 W m⁻² efektivnog forsiranja za
dupliranje (provereno). Etminanovo forsiranje CO2 je oko 10 % iznad Myhreovog logaritma kod 2000 ppm (provereno,
apstrakt), a kod 1120 ppm manje od toga (moja procena) — daleko ispod grešaka modela u ovom radu (faktor 2 do 3).

## Metan je bliži kvadratnom korenu

    ΔF_CH4 ≈ 0.036 · (√M − √M₀)        (Myhre i sar., 1998; IPCC TAR tabela 6.2), M u ppb (provereno u sekundarnim izvorima)

uz popravku za preklapanje sa N2O koju ovde zanemarujemo. Posredni efekti metana (ozon, vodena para u
stratosferi) znatno dodaju na neposredno forsiranje (AR6, poglavlje 7; tačan udeo: proveri pre citiranja);
Etminan i sar. (2016) su neposredno forsiranje CH4 za 1750–2011 podigli sa 0.48 na 0.61 W m⁻² (provereno).
U ovom radu posredni efekti ulaze u naučenu jačinu odgovora.

## Temperatura prati forsiranje, sa kašnjenjem

Promena globalne srednje temperature je forsiranje puta osetljivost, i dostiže se sa zakašnjenjem, jer okean
upija toplotu:

    ΔT(t) = λ · ΔF u ravnoteži;   ΔT kasni za ΔF godinama do vekovima na putu do ravnoteže.

Ravnotežna klimatska osetljivost (ECS) je zagrevanje za jedno dupliranje kad se sistem smiri; prolazni odgovor
(TCR) je zagrevanje u trenutku dupliranja pri porastu od 1 % godišnje. Za NorESM2-LM je ECS = 2.54 K
(Gregoryjeva metoda, prvih 150 godina abrupt-4xCO2) i TCR = 1.48 K (Seland i sar., 2020, Geosci. Model Dev. 13,
6165–6200, doi:10.5194/gmd-13-6165-2020; provereno, odeljak 4.3); naša kalibracija FaIR-a na NorESM-ove
istorijske i SSP simulacije dala je ECS 2.2–2.3 K i TCR 1.4–1.6 K, što se slaže.

## Šta ovo fiksira u modelu, a šta ostavlja otvoreno

U modelu se sledeća vrednost globalne latentne promenljive predviđa iz njene sopstvene prošlosti i iz
forsiranja. Kad je fizički oblik uključen, deo koji potiče od forsiranja glasi

    a · Σ_j w_j · ln(CO2_j / CO2_PI)  +  b · Σ_j v_j · (√(CH4_j / CH4_PI) − 1)

gde j ide preko vremenskih prozora i dugih proseka svakog gasa, w i v su attention težine (koji vremenski
razmaci su bitni), a a i b su dva naučena broja: jačina odgovora po dupliranju CO2 i po jedinici √CH4. Oblik je
fiksiran; uče se samo jačina i težine po razmacima. Trening scenariji sadrže otprilike jedno dupliranje CO2
(280 → 600 ppm), iz čega se a određuje; odgovor na dva dupliranja (4 × CO2) onda sledi iz oblika, a ne iz
težina koje trening podaci nikad nisu ograničili.

Šta ovo ne rešava: brzinu. Logaritamski oblik kaže koliko je zagrevanje kad se sistem smiri, a ne koliko brzo
dotle stiže. Zakasneli deo odgovora (spori rast posle skoka) je zaseban problem i traži ili sporu promenljivu u
modelu ili trening podatke u kojima CO2 prestane da raste, a zagrevanje se nastavi.

Ograde koje treba navesti u tezi: (1) logaritam je približan i slabi kod vrlo visokog CO2 (Byrne i Goldblatt,
2014, Geophys. Res. Lett. 41(1), 152–160, doi:10.1002/2013GL058456; provereno); (2) osetljivost λ nije sasvim konstantna — NorESM se po dupliranju greje
nešto više kod 4 × CO2 nego kod 2 × CO2; (3) preklapanje i posredni efekti metana su utopljeni u b;
(4) nametanje oblika je pretpostavka; to je pretpostavka koju pravi svaki jednostavan klimatski model (FaIR,
MAGICC), i upravo ona omogućava da se odgovor odredi iz scenarija koji pokrivaju samo jedno dupliranje.
