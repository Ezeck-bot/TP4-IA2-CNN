## But du TP

Le TP sert à intégrer mon modèle générer au TP précédent dans un serveur MCP, avec deux outils (analyser et entraîner) et une ressource (les catégories). 
Il se base sur le CNN du TP précédent, entraîné sur les images GTSRB en .ppm. L'analyse doit retourné un résultat lisible avec un pourcentage de confiance, et une image illisible donne un message d'erreur.

## Réponse aux questions

1. Cycle de vie : 
Le modèle n'est chargé qu'une seule fois, au démarrage du serveur, puis gardé en mémoire. Le chargement de TensorFlow est lent, donc un thread est lancé d'arrière-plan pour que le serveur réponde tout de suite à la connexion du client MCP.

Le service possède un état explicite, protégé par un verrou :

CHARGEMENT : le modèle n'est pas encore en mémoire ;
PRET : inférence et entraînement acceptés ;
ENTRAINEMENT : les poids sont en cours de modification ;
ERREUR : le chargement a échoué (fichier absent ou corrompu).

Les deux outils refusent de traiter une image hors de l'état PRET et répondent par un message clair (« Service indisponible, réessayez plus tard »), sans planter ni attendre.

asyncio.to_thread. Les appels TensorFlow sont bloquants. Cette fonction les sort de la boucle d'événements pour que le serveur continue de répondre.

2. Sécurité et fiabilité : Le LLM pourrait demander à lire un fichier en dehors du dossier autorisé (src/samva/data). mes mécanistes déterministe pour pour atténuer cela sont : 
- Le chemin est résolu avec resolve() (ce qui élimine les .. et les liens symboliques), puis vérifié avec is_relative_to ;
- Seul les extensions .ppm sont acceptés ;
-  des message d'erreur sont retournés pour chaque situation pour ne rien révéler du système de fichiers.

## Mes remarques

pour lancer mon serv : uv run fastmcp dev inspector src/samva/serveur/serveur_mcp.py    

l'un des but du TP était qu'on travail plus notre gestion des erreurs car avce le TP précédent on a été laxiste

Lorsque j'entraine mon modele sur une image la perte est élévé au premier plus je l'entraine plus la perte est faible. Aussi plus la perte est faible plus lorsque je vais aller analyer cette image plus le niveau de confiance sera élevé.